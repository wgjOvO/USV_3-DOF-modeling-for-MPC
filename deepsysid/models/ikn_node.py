import json
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils import data

from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.tracker.base import BaseEventTracker
from deepsysid.models import utils

logger = logging.getLogger(__name__)

class CouplingNetwork(nn.Module):
    """用于 IKN 内部的非线性耦合函数 H_i"""
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        return self.net(x)

class InvertibleBlock(nn.Module):
    """单个可逆模块：z = [z1, z2], y1 = z1, y2 = z2 + H(z1)"""
    def __init__(self, split_dim1: int, split_dim2: int, hidden_dim: int):
        super().__init__()
        self.split_dim1 = split_dim1
        self.split_dim2 = split_dim2
        self.H = CouplingNetwork(split_dim1, split_dim2, hidden_dim)

    def forward(self, z):
        z1, z2 = torch.split(z, [self.split_dim1, self.split_dim2], dim=-1)
        y1 = z1
        y2 = z2 + self.H(z1)
        return torch.cat([y1, y2], dim=-1)

    def inverse(self, y):
        y1, y2 = torch.split(y, [self.split_dim1, self.split_dim2], dim=-1)
        z1 = y1
        z2 = y2 - self.H(y1)
        return torch.cat([z1, z2], dim=-1)

class IKN(nn.Module):
    """可逆 Koopman 网络 (带零填充升维)"""
    def __init__(self, state_dim: int, num_blocks: int, hidden_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        # 论文将 3 自由度状态零填充到 6 维隐空间
        self.latent_dim = state_dim * 2 
        dim1 = self.latent_dim // 2
        dim2 = self.latent_dim - dim1
        
        for _ in range(num_blocks):
            self.blocks.append(InvertibleBlock(dim1, dim2, hidden_dim))
            # 交叉维度以保证所有维度都被充分混合
            dim1, dim2 = dim2, dim1

    def forward(self, x):
        # 零填充升维: [u, v, r] -> [u, v, r, 0, 0, 0]
        zeros = torch.zeros_like(x)
        z = torch.cat([x, zeros], dim=-1)
        for block in self.blocks:
            z = block(z)
        return z

    def inverse(self, y):
        for block in reversed(self.blocks):
            y = block.inverse(y)
        # 截断恢复原维度: [u, v, r, 0, 0, 0] -> [u, v, r]
        return y[..., :y.shape[-1]//2]

class NeuralODEVectorField(nn.Module):
    """隐空间中的连续时间动态 G(y, \Delta u_c)"""
    def __init__(self, latent_dim: int, control_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + control_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
    def forward(self, t, y, delta_u):
        # 论文要求输入隐状态 y 和 控制增量 delta_u
        x = torch.cat([y, delta_u], dim=-1)
        return self.net(x)

def rk4_step(ode_func, y, delta_u, dt):
    """为了与你现有的 CasADi MPC 部署对齐，这里使用显式 RK4 替代 torchdiffeq"""
    k1 = ode_func(0, y, delta_u)
    k2 = ode_func(0, y + 0.5 * dt * k1, delta_u)
    k3 = ode_func(0, y + 0.5 * dt * k2, delta_u)
    k4 = ode_func(0, y + dt * k3, delta_u)
    return y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

class IKNNodeConfig(DynamicIdentificationModelConfig):
    hidden_dim: int = 64
    ikn_blocks: int = 4
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 200
    sequence_length: int = 10
    dt: float = 0.1

class IKNNodeModel(DynamicIdentificationModel):
    CONFIG = IKNNodeConfig
    def __init__(self, config: Optional[IKNNodeConfig]):
        super().__init__(config)
        if config is None:
            return
        self.config = config
        self.device = torch.device(config.device_name)
        self.state_dim = len(config.state_names)
        self.control_dim = len(config.control_names)
        self.dt = config.dt
        
        self.ikn = IKN(self.state_dim, config.ikn_blocks, config.hidden_dim).to(self.device)
        self.vector_field = NeuralODEVectorField(
            self.ikn.latent_dim, self.control_dim, config.hidden_dim
        ).to(self.device)

        self.optimizer = optim.Adam(
            list(self.ikn.parameters()) + list(self.vector_field.parameters()),
            lr=config.lr,
        )
        self.loss_fn = nn.MSELoss()
        
        self.state_mean = None; self.state_std = None
        self.control_mean = None; self.control_std = None

    def train(self, control_seqs, state_seqs, initial_seqs=None, tracker=BaseEventTracker()):
        self.control_mean, self.control_std = utils.mean_stddev(control_seqs)
        self.state_mean, self.state_std = utils.mean_stddev(state_seqs)
        
        X_init_list, Delta_U_seq_list, X_target_list = [], [], []
        H = self.config.sequence_length
        
        for X_seq, U_seq in zip(state_seqs, control_seqs):
            X_norm = utils.normalize(X_seq, self.state_mean, self.state_std)
            U_norm = utils.normalize(U_seq, self.control_mean, self.control_std)
            
            # 论文核心：计算控制增量 Delta u_c
            Delta_U = np.zeros_like(U_norm)
            Delta_U[1:] = U_norm[1:] - U_norm[:-1]
            
            for i in range(len(X_norm) - H):
                X_init_list.append(X_norm[i])
                Delta_U_seq_list.append(Delta_U[i : i + H])
                X_target_list.append(X_norm[i + 1 : i + 1 + H])

        dataset = data.TensorDataset(
            torch.tensor(np.array(X_init_list), dtype=torch.float32, device=self.device),
            torch.tensor(np.array(Delta_U_seq_list), dtype=torch.float32, device=self.device),
            torch.tensor(np.array(X_target_list), dtype=torch.float32, device=self.device)
        )
        loader = data.DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        self.ikn.train()
        self.vector_field.train()
        epoch_losses = []
        
        for epoch in range(self.config.epochs):
            total_loss = 0.0
            for batch_x_init, batch_delta_u, batch_x_target in loader:
                self.optimizer.zero_grad()
                
                # f-IKN：将物理状态编码至隐空间
                y_curr = self.ikn(batch_x_init)
                pred_list = []
                
                for t in range(H):
                    delta_u_curr = batch_delta_u[:, t, :]
                    # 隐空间内的连续时间演化 (NeuralODE RK4 积分)
                    y_curr = rk4_step(self.vector_field, y_curr, delta_u_curr, self.dt)
                    
                    # i-IKN：解码回物理空间
                    x_pred = self.ikn.inverse(y_curr)
                    pred_list.append(x_pred.unsqueeze(1))
                
                pred_seq = torch.cat(pred_list, dim=1)
                loss = self.loss_fn(pred_seq, batch_x_target)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ikn.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(self.vector_field.parameters(), 1.0)
                self.optimizer.step()
                total_loss += loss.item()
            
            logger.info(f"Epoch {epoch+1}/{self.config.epochs} | Loss: {total_loss/len(loader):.6f}")
            epoch_losses.append([epoch, total_loss / len(loader)])
            
        return dict(epoch_loss=np.array(epoch_losses, dtype=np.float64))

    def simulate(self, initial_control, initial_state, control, x0=None, initial_x0=None):
        self.ikn.eval()
        self.vector_field.eval()
        
        norm_control = utils.normalize(control, self.control_mean, self.control_std)
        norm_init_control = utils.normalize(initial_control, self.control_mean, self.control_std)
        norm_init_state = utils.normalize(initial_state, self.state_mean, self.state_std)
        
        # 计算初始的控制增量
        curr_u = torch.tensor(norm_init_control[-1:], dtype=torch.float32).to(self.device)
        curr_x = torch.tensor(norm_init_state[-1:], dtype=torch.float32).to(self.device)
        control_tensor = torch.tensor(norm_control, dtype=torch.float32).to(self.device)
        
        pred_states = []
        with torch.no_grad():
            # 先将初始状态编码到隐空间
            y_curr = self.ikn(curr_x)
            
            for i in range(control_tensor.shape[0]):
                next_u = control_tensor[i:i+1]
                delta_u = next_u - curr_u
                
                # 隐空间积分
                y_curr = rk4_step(self.vector_field, y_curr, delta_u, self.dt)
                # 解码到物理空间
                x_next = self.ikn.inverse(y_curr)
                
                pred_states.append(x_next.cpu().numpy().flatten())
                curr_u = next_u

        return utils.denormalize(np.array(pred_states), self.state_mean, self.state_std)

    def save(self, file_path: Tuple[str, ...], tracker=BaseEventTracker()):
        torch.save({
            'ikn': self.ikn.state_dict(),
            'vector_field': self.vector_field.state_dict()
        }, file_path[0])
        with open(file_path[1], 'w') as f:
            json.dump({
                'state_mean': self.state_mean.tolist(), 'state_std': self.state_std.tolist(),
                'control_mean': self.control_mean.tolist(), 'control_std': self.control_std.tolist()
            }, f)

    def load(self, file_path: Tuple[str, ...]):
        chkpt = torch.load(file_path[0], map_location=self.device)
        self.ikn.load_state_dict(chkpt['ikn'])
        self.vector_field.load_state_dict(chkpt['vector_field'])
        with open(file_path[1], 'r') as f:
            n = json.load(f)
            self.state_mean, self.state_std = np.array(n['state_mean']), np.array(n['state_std'])
            self.control_mean, self.control_std = np.array(n['control_mean']), np.array(n['control_std'])

    def get_file_extension(self) -> Tuple[str, ...]: return 'pth', 'json'
    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.ikn.parameters()) + sum(p.numel() for p in self.vector_field.parameters())