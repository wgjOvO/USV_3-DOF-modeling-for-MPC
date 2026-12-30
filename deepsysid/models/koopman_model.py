import numpy as np
import torch
from typing import Optional, List, Dict, Tuple
from sklearn.preprocessing import StandardScaler

# 从 deepsysid 引入基类与工具
from deepsysid.models.base import (
    DynamicIdentificationModel, 
    DynamicIdentificationModelConfig
)
from deepsysid.tracker.base import BaseEventTracker

# 引入你的 Koopman 核心代码
from koopman.core.koopman_core import KoopmanNetCtrl, KoopDNN 


class KoopmanConfig(DynamicIdentificationModelConfig):
    """Koopman 网络的超参数配置，可通过 patrolship.json 进行动态网格搜索"""
    encoder_hidden_depth: int = 2
    encoder_hidden_width: int = 64
    encoder_output_dim: int = 12       # 升维空间维度
    activation_type: str = 'relu'
    first_obs_const: bool = True
    override_C: bool = True
    batch_size: int = 16
    epochs: int = 200
    lr: float = 0.001
    l2_reg: float = 1e-4
    l1_reg: float = 0.0
    lifted_loss_penalty: float = 0.5
    optimizer: str = 'adam'
    sequence_length: int = 1


class KoopmanModel(DynamicIdentificationModel):
    CONFIG = KoopmanConfig

    def __init__(self, config: Optional[KoopmanConfig]) -> None:
        super().__init__(config)
        if config is None:
            return
        
        self.config = config
        self.device_name = config.device_name
        
        self.nx = len(config.state_names)  
        self.nu = len(config.control_names)
        
        # 封装为 KoopmanNet 所需的参数字典
        self.net_params = {
            'state_dim': self.nx,
            'ctrl_dim': self.nu,
            'encoder_hidden_depth': config.encoder_hidden_depth,
            'encoder_hidden_width': config.encoder_hidden_width,
            'encoder_output_dim': config.encoder_output_dim,
            'activation_type': config.activation_type,
            'first_obs_const': int(config.first_obs_const),
            'override_C': config.override_C,
            'batch_size': config.batch_size,
            'epochs': config.epochs,
            'lr': config.lr,
            'l2_reg': config.l2_reg,
            'l1_reg': config.l1_reg,
            'lifted_loss_penalty': config.lifted_loss_penalty,
            'optimizer': config.optimizer
        }
        
        self.net = None
        self.koop_dnn = None

    def train(
        self,
        control_seqs: List[np.ndarray],
        state_seqs: List[np.ndarray],
        initial_seqs: Optional[List[np.ndarray]] = None,
        tracker: BaseEventTracker = BaseEventTracker(),
    ) -> Optional[Dict[str, np.ndarray]]:
        
        # 1. 现场拟合数据标准化器 (Standardizer)
        # 将 deepsysid 传入的列表数据展平，用于计算均值和标准差
        flat_x = np.vstack(state_seqs)
        flat_u = np.vstack(control_seqs)
        
        standardizer_x = StandardScaler().fit(flat_x)
        standardizer_u = StandardScaler().fit(flat_u)
        
        # 2. 实例化 Koopman 网络与训练管线
        self.net = KoopmanNetCtrl(
            self.net_params, 
            standardizer_x=standardizer_x, 
            standardizer_u=standardizer_u
        )
        self.koop_dnn = KoopDNN(self.net)
        
        num_traj = len(state_seqs)

        # 多步自由滚动：升维一次，之后在提升空间里走 H 步，损失是这 H 个速度的均方误差
        horizon = int(self.config.sequence_length)
        if horizon < 1:
            raise ValueError("sequence_length must be positive")
        self.net.construct_net()
        self.koop_dnn.set_optimizer_()
        self._fit_loss_scaler(state_seqs)
        windows = self._multistep_windows(state_seqs, control_seqs, horizon)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(*windows),
            batch_size=self.config.batch_size,
            shuffle=True,
        )
        print(
            f"========== Koopman-USV multi-step loss H={horizon}, "
            f"windows={windows[0].shape[0]}, trajectories={num_traj} =========="
        )
        self.net.train()
        for epoch in range(self.config.epochs):
            total = 0.0
            for init_state, control_seq, target_seq in loader:
                self.koop_dnn.optimizer.zero_grad()
                predicted = self._rollout_scaled(init_state, control_seq)
                loss = torch.mean((predicted - target_seq) ** 2)
                if self.config.l1_reg > 0.0:
                    loss = loss + self.config.l1_reg * self.net.get_l1_norm_()
                loss.backward()
                self.koop_dnn.optimizer.step()
                total += float(loss.detach())
            if (epoch + 1) % 10 == 0 or epoch + 1 == self.config.epochs:
                print(
                    f"Epoch {epoch + 1}/{self.config.epochs} | "
                    f"H={horizon} loss: {total / len(loader):.6f}"
                )
        self.koop_dnn.construct_koopman_model()
        print("========== Koopman-USV 训练完成并固化线性算子 ==========")
        return None

    def _fit_loss_scaler(self, state_seqs: List[np.ndarray]) -> None:
        """Match the one-step scaler used when the bilinear matrices are built."""
        deltas = []
        for sequence in state_seqs:
            scaled = self.net.standardizer_x.transform(np.asarray(sequence, dtype=np.float64))
            if scaled.shape[0] >= 2:
                deltas.append(scaled[1:] - scaled[:-1])
        if not deltas:
            raise ValueError("Koopman needs trajectories with at least 2 samples.")
        delta = np.vstack(deltas)
        self.net.loss_scaler_x = torch.tensor(np.std(delta, axis=0), dtype=torch.float32)
        self.net.loss_scaler_z = float(np.std(delta))
        first = int(self.net_params["first_obs_const"])
        encoder_dim = int(self.net_params["encoder_output_dim"])
        if self.net_params["override_C"]:
            scaler = np.concatenate(
                (
                    np.ones(first, dtype=np.float32),
                    self.net.loss_scaler_x.numpy(),
                    np.full(encoder_dim, self.net.loss_scaler_z, dtype=np.float32),
                )
            )
        else:
            scaler = np.concatenate(
                (
                    np.ones(first, dtype=np.float32),
                    np.full(encoder_dim, self.net.loss_scaler_z, dtype=np.float32),
                )
            )
        self._loss_scaler = torch.tensor(scaler, dtype=torch.float32)

    def _multistep_windows(
        self,
        state_seqs: List[np.ndarray],
        control_seqs: List[np.ndarray],
        horizon: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        initials, controls, targets = [], [], []
        for state_seq, control_seq in zip(state_seqs, control_seqs):
            length = min(len(state_seq), len(control_seq))
            if length <= horizon:
                continue
            state_seq = np.asarray(state_seq[:length], dtype=np.float64)
            control_seq = np.asarray(control_seq[:length], dtype=np.float64)
            for index in range(length - horizon):
                initials.append(state_seq[index])
                controls.append(control_seq[index : index + horizon])
                targets.append(state_seq[index + 1 : index + 1 + horizon])
        if not initials:
            raise ValueError(
                f"No Koopman windows. Each trajectory must be longer than sequence_length={horizon}."
            )
        initial_t = torch.tensor(
            self.net.standardizer_x.transform(np.asarray(initials)), dtype=torch.float32
        )
        control_t = torch.tensor(
            self.net.standardizer_u.transform(np.vstack(controls)).reshape(len(controls), horizon, -1),
            dtype=torch.float32,
        )
        target_t = torch.tensor(
            self.net.standardizer_x.transform(np.vstack(targets)).reshape(len(targets), horizon, -1),
            dtype=torch.float32,
        )
        return initial_t, control_t, target_t

    def _rollout_scaled(self, init_state: torch.Tensor, control_seq: torch.Tensor) -> torch.Tensor:
        """Roll the same bilinear map ``simulate`` uses. States stay standardized."""
        first = int(self.net_params["first_obs_const"])
        control_dim = int(self.net_params["ctrl_dim"])
        width = self.net.n_tot
        scaler = self._loss_scaler
        encoded = self.net.encode_forward_(init_state)
        ones = torch.ones(init_state.shape[0], first, dtype=init_state.dtype)
        if self.net_params["override_C"]:
            lifted = torch.cat((ones, init_state, encoded), dim=1)
            decoder = self.net.C
        else:
            lifted = torch.cat((ones, encoded), dim=1)
            decoder = self.net.projection_fc.weight
        predicted = []
        for step in range(control_seq.shape[1]):
            drift, act = self.net.construct_drift_act_matrix_()
            drift = torch.cat((drift[:first], drift[first:] * scaler[first:].unsqueeze(1)), dim=0)
            drift = drift + torch.eye(width, dtype=drift.dtype)
            scaled_act = []
            for index in range(control_dim):
                start = width * index
                scaled_act.append(act[:, start : start + width] * scaler.unsqueeze(1))
            act = torch.cat(scaled_act, dim=1)
            control = control_seq[:, step, :]
            lifted_input = torch.cat([control[:, index : index + 1] * lifted for index in range(control_dim)], dim=1)
            lifted = lifted @ drift.T + lifted_input @ act.T
            predicted.append((lifted @ decoder.T).unsqueeze(1))
        return torch.cat(predicted, dim=1)

    def simulate(
        self,
        initial_control: np.ndarray,
        initial_state: np.ndarray,
        control: np.ndarray,
        x0: Optional[np.ndarray] = None,
        initial_x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        
        # 提取当前步长状态（演化窗口的最后一帧）并进行标准化
        x_curr = initial_state[-1:] # Shape: (1, nx)
        x_scaled = self.koop_dnn.net.standardizer_x.transform(x_curr)
        
        # 绕过原代码中存在 typo 的 net.encode，采用安全的显式 Lift 逻辑
        x_t = torch.from_numpy(x_scaled.astype(np.float32)).float()
        enc_out = self.koop_dnn.net.encode_forward_(x_t).detach().numpy()
        
        first_obs_const = int(self.net_params['first_obs_const'])
        override_C = bool(self.net_params['override_C'])
        
        if override_C:
            z_curr = np.concatenate((np.ones((1, first_obs_const)), x_scaled[:, :self.nx], enc_out), axis=1).flatten()
        else:
            z_curr = np.concatenate((np.ones((1, first_obs_const)), enc_out), axis=1).flatten()
            
        A = self.koop_dnn.A
        B = self.koop_dnn.B
        C = self.koop_dnn.C
        
        pred_states = []
        
        # 执行开环多步演化预测
        for i in range(control.shape[0]):
            # 同样对输入控制进行实时标准化
            u_curr = control[i:i+1]
            u_scaled = self.koop_dnn.net.standardizer_u.transform(u_curr).flatten()
            
            # 双线性控制项组装 (z_k \otimes u_k)
            z_u = np.concatenate([u_scaled[j] * z_curr for j in range(self.nu)])
            
            # 高维空间状态步进: z_{k+1} = A * z_k + B * (z_k \otimes u_k)
            z_next = A @ z_curr + B @ z_u
            
            # 提取/投影回原空间（得到的是标准化后的下一时刻状态）
            x_scaled_next = C @ z_next
            
            # 反标准化回船舶物理实际单位单位 [u, v, r, sin, cos]
            x_phys_next = self.koop_dnn.net.standardizer_x.inverse_transform(x_scaled_next.reshape(1, -1)).flatten()
            
            pred_states.append(x_phys_next)
            z_curr = z_next
            
        return np.array(pred_states)

    def save(self, file_path: Tuple[str, ...], tracker: BaseEventTracker = BaseEventTracker()) -> None:
        # 将整个训练完的 koop_dnn 对象（包含网络、标准化器、系统矩阵）完整序列化保存
        torch.save(self.koop_dnn, file_path[0])
       

    def load(self, file_path: Tuple[str, ...]) -> None:
        # 恢复时直接加载完整对象，加上 weights_only=False 绕过 PyTorch 2.6 的安全拦截
        self.koop_dnn = torch.load(file_path[0], weights_only=False)
        self.net = self.koop_dnn.net
        
        

    def get_file_extension(self) -> Tuple[str, ...]:
        return ('.pth',)

    def get_parameter_count(self) -> int:
        if self.net is None:
            return 0
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)