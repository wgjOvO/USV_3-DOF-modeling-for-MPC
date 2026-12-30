import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, List, Dict, Tuple
import sys
import os

from deepsysid.models.base import DynamicIdentificationModel, DynamicIdentificationModelConfig
from deepsysid.tracker.base import BaseEventTracker

# 🚨 恢复两个 MNODE-code 嵌套的正确路径
mnode_model_dir = "/home/wgj/deepsysid_3DOF/venv/lib/python3.10/site-packages/MNODE-code/MNODE-code/Model"
mnode_parent_dir = "/home/wgj/deepsysid_3DOF/venv/lib/python3.10/site-packages/MNODE-code/MNODE-code"

if mnode_model_dir not in sys.path:
    sys.path.insert(0, mnode_model_dir)
if mnode_parent_dir not in sys.path:
    sys.path.insert(0, mnode_parent_dir)

try:
    from model import FCNN
except ImportError as e:
    raise ImportError(f"导入失败，请检查路径 {mnode_model_dir} 下是否存在 model.py。详细错误: {e}")

# ==========================================
# 2. 纯净版 RK4 积分器
# ==========================================
def rk4_step(ode_func, state, control, dt):
    k1 = ode_func(0, state, control)
    k2 = ode_func(0, state + 0.5 * dt * k1, control)
    k3 = ode_func(0, state + 0.5 * dt * k2, control)
    k4 = ode_func(0, state + dt * k3, control)
    
    next_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return next_state

# ==========================================
# 3. 超参数配置类
# ==========================================
class ShipMNODEConfig(DynamicIdentificationModelConfig):
    hidden_dim: int = 64
    layers: int = 3      
    epochs: int = 200
    lr: float = 1e-3
    batch_size: int = 64
    dt: float = 0.1 
    sequence_length: int = 1  # 新增：多步预测的滑动窗口长度，默认为1     

# ==========================================
# 4. 纯 3-DOF NODE：状态和推力一起送进网络
# ==========================================
class MBDNODE_USV_ODE(nn.Module):
    """3-DOF NODE vector field.

    Input is the concatenation of body velocity ``[u, v, r]`` and thrust
    ``[thrust_port, thrust_stbd]``. The network outputs the velocity derivative.
    RK4 integrates that derivative over one control period.
    """

    def __init__(self, internal_net):
        super().__init__()
        self.internal_net = internal_net

    def forward(self, t, state, control):
        del t
        features = torch.cat((state, control), dim=-1)
        return self.internal_net(features)[:, :3]

# ==========================================
# 5. Deepsysid 框架适配主类
# ==========================================
class MNODEWrapperModel(DynamicIdentificationModel):
    CONFIG = ShipMNODEConfig

    def __init__(self, config: Optional[ShipMNODEConfig]) -> None:
        super().__init__(config)
        if config is None:
            return
            
        self.config = config 
        self.dt = config.dt
        self.epochs = config.epochs
        self.lr = config.lr
        self.device = torch.device(config.device_name)
        
        # FCNN 输入维数是 1 + d_input_interest。状态 3 维加推力 2 维，所以取 4。
        self.internal_net = FCNN(
            num_bodys=2,
            layers=config.layers,
            width=config.hidden_dim,
            d_input_interest=4,
        ).to(self.device)

        self.ode_func = MBDNODE_USV_ODE(self.internal_net).to(self.device)
        self.optimizer = optim.Adam(self.internal_net.parameters(), lr=self.lr)

    def train(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
        initial_seqs: Optional[List[np.ndarray]] = None,
        tracker: BaseEventTracker = BaseEventTracker(),
    ) -> Optional[Dict[str, np.ndarray]]:
        
        # 读取 JSON 配置中的多步展开长度 H
        H = self.config.sequence_length
        
        # ==========================================
        # 多步滑动窗口数据准备
        # ==========================================
        X_init_list, U_seq_list, X_target_list = [], [], []
        
        for X_seq, U_seq in zip(state_seqs, control_seqs):
            seq_len = len(X_seq)
            for i in range(seq_len - H):
                X_init_list.append(X_seq[i, :])                    # 初始状态
                U_seq_list.append(U_seq[i : i + H, :])             # H步控制输入
                X_target_list.append(X_seq[i + 1 : i + 1 + H, :])  # H步目标状态
                
        X_init = torch.tensor(np.array(X_init_list), dtype=torch.float32).to(self.device)
        U_seqs = torch.tensor(np.array(U_seq_list), dtype=torch.float32).to(self.device)
        X_targets = torch.tensor(np.array(X_target_list), dtype=torch.float32).to(self.device)
        
        dataset = torch.utils.data.TensorDataset(X_init, U_seqs, X_targets)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
        
        print(f"========== 纯 NODE USV (多步预测 BPTT, H={H}) ==========")
        self.internal_net.train()
        
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_x_init, batch_u_seq, batch_x_target in loader:
                self.optimizer.zero_grad()
                
                # ==========================================
                # 多步前向展开
                # ==========================================
                z_curr = batch_x_init
                pred_list = []
                for t in range(H):
                    u_curr = batch_u_seq[:, t, :]
                    z_curr = rk4_step(self.ode_func, z_curr, u_curr, self.dt)
                    pred_list.append(z_curr.unsqueeze(1))
                
                # 拼接序列计算 3-DOF MSE Loss
                pred_seq = torch.cat(pred_list, dim=1)
                loss = torch.mean((pred_seq - batch_x_target)**2)
                
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.epochs} | Loss: {total_loss/len(loader):.6f}")
                
        return None

    def simulate(
        self,
        initial_control: np.ndarray,
        initial_state: np.ndarray,
        control: np.ndarray,
        x0: Optional[np.ndarray] = None,
        initial_x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        
        self.internal_net.eval()
        curr_state = torch.tensor(initial_state[-1:], dtype=torch.float32).to(self.device)
        control_tensor = torch.tensor(control, dtype=torch.float32).to(self.device)
        pred_states = []
        
        with torch.no_grad():
            for i in range(control_tensor.shape[0]):
                u_curr = control_tensor[i:i+1]
                next_state = rk4_step(self.ode_func, curr_state, u_curr, self.dt)
                pred_states.append(next_state.cpu().numpy().flatten())
                curr_state = next_state
                
        return np.array(pred_states)

    def save(self, file_path: Tuple[str, ...], tracker: BaseEventTracker = BaseEventTracker()) -> None:
        torch.save({
            'net_state_dict': self.internal_net.state_dict(),
            'dt': self.dt,
            'hidden_dim': self.config.hidden_dim,
            'layers': self.config.layers,
            'control_affine': False,
        }, file_path[0])

    def load(self, file_path: Tuple[str, ...]) -> None:
        checkpoint = torch.load(file_path[0], weights_only=False, map_location=self.device)
        if 'B_matrix_state_dict' in checkpoint or checkpoint.get('control_affine', False):
            raise RuntimeError(
                "这份权重还是带推力仿射结构的 MBD。当前模型是纯 NODE，需要重新训练。"
            )
        self.dt = checkpoint['dt']
        self.internal_net = FCNN(
            num_bodys=2,
            layers=checkpoint['layers'],
            width=checkpoint['hidden_dim'],
            d_input_interest=4,
        ).to(self.device)
        self.internal_net.load_state_dict(checkpoint['net_state_dict'])
        self.ode_func = MBDNODE_USV_ODE(self.internal_net).to(self.device)

    def get_file_extension(self) -> Tuple[str, ...]: return ('.pth',)
    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.internal_net.parameters() if p.requires_grad)


# 旧消融类名保留，结构和主模型相同。
NonAffine_USV_ODE = MBDNODE_USV_ODE
        