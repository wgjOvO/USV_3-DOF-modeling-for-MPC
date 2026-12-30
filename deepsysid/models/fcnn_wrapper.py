import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, List, Dict, Tuple
import sys

from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.tracker.base import BaseEventTracker

# ==========================================
# 0. 注入 MNODE-code 的包围路径
# ==========================================
mnode_model_dir = "/home/wgj/deepsysid_3DOF/venv/lib/python3.10/site-packages/MNODE-code/MNODE-code/Model"
mnode_parent_dir = "/home/wgj/deepsysid_3DOF/venv/lib/python3.10/site-packages/MNODE-code/MNODE-code"

if mnode_model_dir not in sys.path:
    sys.path.insert(0, mnode_model_dir)
if mnode_parent_dir not in sys.path:
    sys.path.insert(0, mnode_parent_dir)

try:
    from model import FCNN
except ImportError as e:
    raise ImportError(f"导入失败，请检查路径。详细错误: {e}")

# ==========================================
# 1. 纯净版 RK4 积分器 & 共享配置
# ==========================================
def rk4_step(ode_func, state, control, dt):
    k1 = ode_func(0, state, control)
    k2 = ode_func(0, state + 0.5 * dt * k1, control)
    k3 = ode_func(0, state + 0.5 * dt * k2, control)
    k4 = ode_func(0, state + dt * k3, control)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

class ShipFCNNConfig(DynamicIdentificationModelConfig):
    hidden_dim: int = 64
    layers: int = 3
    epochs: int = 150
    lr: float = 1e-3
    batch_size: int = 64
    dt: float = 0.1

# ==========================================
# 2. 模型 A：纯离散 FCNN (单步状态映射，无积分，无物理)
# ==========================================
class PureFCNNWrapperModel(DynamicIdentificationModel):
    CONFIG = ShipFCNNConfig

    def __init__(self, config: Optional[ShipFCNNConfig]) -> None:
        super().__init__(config)
        if config is None: return
        self.config = config 
        self.dt = config.dt
        self.epochs = config.epochs
        self.lr = config.lr
        self.device = torch.device(config.device_name)
        
        # d_input_interest=4 使得总输入为 5 维 (u, v, r, thrust_port, thrust_stbd)
        self.internal_net = FCNN(
            num_bodys=2, layers=config.layers, width=config.hidden_dim, d_input_interest=4           
        ).to(self.device)
        self.optimizer = optim.Adam(self.internal_net.parameters(), lr=self.lr)

    def train(self, control_seqs, state_seqs, initial_seqs=None, tracker=BaseEventTracker()):
        X_curr, X_next_target, U_curr = [], [], []
        for X_seq, U_seq in zip(state_seqs, control_seqs):
            X_curr.append(X_seq[:-1, :])
            X_next_target.append(X_seq[1:, :])
            U_curr.append(U_seq[:-1, :])
            
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(np.vstack(X_curr), dtype=torch.float32).to(self.device),
            torch.tensor(np.vstack(U_curr), dtype=torch.float32).to(self.device),
            torch.tensor(np.vstack(X_next_target), dtype=torch.float32).to(self.device)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
        
        print("========== 模型 A: 纯离散 FCNN 训练开始 ==========")
        self.internal_net.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_x, batch_u, batch_x_next in loader:
                self.optimizer.zero_grad()
                # 【核心差异 1】：直接映射状态，没有积分过程
                inputs = torch.cat([batch_x, batch_u], dim=1)
                pred_x_next = self.internal_net(inputs)[:, :3] 
                
                loss = nn.MSELoss()(pred_x_next, batch_x_next)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.epochs} | Loss: {total_loss/len(loader):.6f}")
        return None

    def simulate(self, initial_control, initial_state, control, x0=None, initial_x0=None):
        self.internal_net.eval()
        curr_state = torch.tensor(initial_state[-1:], dtype=torch.float32).to(self.device)
        control_tensor = torch.tensor(control, dtype=torch.float32).to(self.device)
        pred_states = []
        with torch.no_grad():
            for i in range(control_tensor.shape[0]):
                # 【核心差异 2】：直接映射下一步状态
                inputs = torch.cat([curr_state, control_tensor[i:i+1]], dim=1)
                next_state = self.internal_net(inputs)[:, :3]
                pred_states.append(next_state.cpu().numpy().flatten())
                curr_state = next_state
        return np.array(pred_states)

    def save(self, file_path, tracker=BaseEventTracker()):
        torch.save({'net_state_dict': self.internal_net.state_dict(), 'dt': self.dt, 'hidden_dim': self.config.hidden_dim, 'layers': self.config.layers}, file_path[0])
    def load(self, file_path):
        chkpt = torch.load(file_path[0], weights_only=False, map_location=self.device)
        self.internal_net = FCNN(num_bodys=2, layers=chkpt['layers'], width=chkpt['hidden_dim'], d_input_interest=4).to(self.device)
        self.internal_net.load_state_dict(chkpt['net_state_dict'])
    def get_file_extension(self): return ('.pth',)
    def get_parameter_count(self): return sum(p.numel() for p in self.internal_net.parameters() if p.requires_grad)


# ==========================================
# 3. 模型 B：FCNN + NODE (黑盒常微分方程，带积分，无物理)
# ==========================================
class PureFCNN_ODE(nn.Module):
    def __init__(self, internal_net):
        super().__init__()
        self.internal_net = internal_net
    def forward(self, t, state, control):
        # 将 state 和 control 拼接，输出导数 (state_dot)
        return self.internal_net(torch.cat([state, control], dim=1))[:, :3]

class FCNNODEWrapperModel(DynamicIdentificationModel):
    CONFIG = ShipFCNNConfig

    def __init__(self, config: Optional[ShipFCNNConfig]) -> None:
        super().__init__(config)
        if config is None: return
        self.config = config 
        self.dt = config.dt
        self.epochs = config.epochs
        self.device = torch.device(config.device_name)
        
        self.internal_net = FCNN(
            num_bodys=2, layers=config.layers, width=config.hidden_dim, d_input_interest=4           
        ).to(self.device)
        self.ode_func = PureFCNN_ODE(self.internal_net).to(self.device)
        self.optimizer = optim.Adam(self.internal_net.parameters(), lr=config.lr)

    def train(self, control_seqs, state_seqs, initial_seqs=None, tracker=BaseEventTracker()):
        X_curr, X_next_target, U_curr = [], [], []
        for X_seq, U_seq in zip(state_seqs, control_seqs):
            X_curr.append(X_seq[:-1, :])
            X_next_target.append(X_seq[1:, :])
            U_curr.append(U_seq[:-1, :])
            
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(np.vstack(X_curr), dtype=torch.float32).to(self.device),
            torch.tensor(np.vstack(U_curr), dtype=torch.float32).to(self.device),
            torch.tensor(np.vstack(X_next_target), dtype=torch.float32).to(self.device)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
        
        print("========== 模型 B: 黑盒 FCNN-NODE 训练开始 ==========")
        self.internal_net.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_x, batch_u, batch_x_next in loader:
                self.optimizer.zero_grad()
                # 【核心差异 1】：输出导数，使用 RK4 积分预测状态
                pred_x_next = rk4_step(self.ode_func, batch_x, batch_u, self.dt)
                loss = nn.MSELoss()(pred_x_next, batch_x_next)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.epochs} | Loss: {total_loss/len(loader):.6f}")
        return None

    def simulate(self, initial_control, initial_state, control, x0=None, initial_x0=None):
        self.internal_net.eval()
        curr_state = torch.tensor(initial_state[-1:], dtype=torch.float32).to(self.device)
        control_tensor = torch.tensor(control, dtype=torch.float32).to(self.device)
        pred_states = []
        with torch.no_grad():
            for i in range(control_tensor.shape[0]):
                # 【核心差异 2】：通过 RK4 积分向未来推演
                next_state = rk4_step(self.ode_func, curr_state, control_tensor[i:i+1], self.dt)
                pred_states.append(next_state.cpu().numpy().flatten())
                curr_state = next_state
        return np.array(pred_states)

    def save(self, file_path, tracker=BaseEventTracker()):
        torch.save({'net_state_dict': self.internal_net.state_dict(), 'dt': self.dt, 'hidden_dim': self.config.hidden_dim, 'layers': self.config.layers}, file_path[0])
    def load(self, file_path):
        chkpt = torch.load(file_path[0], weights_only=False, map_location=self.device)
        self.internal_net = FCNN(num_bodys=2, layers=chkpt['layers'], width=chkpt['hidden_dim'], d_input_interest=4).to(self.device)
        self.internal_net.load_state_dict(chkpt['net_state_dict'])
        self.ode_func = PureFCNN_ODE(self.internal_net).to(self.device)
    def get_file_extension(self): return ('.pth',)
    def get_parameter_count(self): return sum(p.numel() for p in self.internal_net.parameters() if p.requires_grad)