"""
端到端像素级检测架构 - CNN-LSTM混合网络
CNN从ROI图像块学习空间特征
LSTM捕捉时序动态变化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import os
import json


class SimpleCNN(nn.Module):
    """
    简单CNN特征提取器
    用于单个ROI的特征提取
    """
    
    def __init__(self,
                 input_channels: int = 1,
                 input_size: Tuple[int, int] = (64, 64),
                 latent_dim: int = 256,
                 dropout: float = 0.2):
        """
        初始化简单CNN
        
        参数:
            input_channels: 输入通道数（1为灰度，3为RGB）
            input_size: 输入尺寸 (height, width)
            latent_dim: 潜在特征维度
            dropout: Dropout比例
        """
        super(SimpleCNN, self).__init__()
        
        self.input_channels = input_channels
        self.input_size = input_size
        self.latent_dim = latent_dim
        
        # CNN层
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout)
        )
        
        # 计算卷积后的特征图尺寸
        # 每次MaxPool2d(2,2)将尺寸减半
        conv_size_h = input_size[0] // (2 ** 4)
        conv_size_w = input_size[1] // (2 ** 4)
        conv_channels = 256
        
        self.conv_output_dim = conv_channels * conv_size_h * conv_size_w
        
        # 全连接层
        self.fc_latent = nn.Sequential(
            nn.Linear(self.conv_output_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, channels, height, width)
            
        返回:
            潜在特征 (batch_size, latent_dim)
        """
        # CNN特征提取
        x = self.conv_layers(x)
        
        # 展平
        x = x.flatten(1)
        
        # 映射到潜在空间
        x = self.fc_latent(x)
        
        return x
    
    def get_output_dim(self) -> int:
        """
        获取输出维度
        """
        return self.latent_dim


class AttentionCNN(nn.Module):
    """
    带注意力机制的CNN特征提取器
    自动学习ROI中重要的区域
    """
    
    def __init__(self,
                 input_channels: int = 1,
                 input_size: Tuple[int, int] = (64, 64),
                 latent_dim: int = 256,
                 dropout: float = 0.2):
        """
        初始化带注意力的CNN
        """
        super(AttentionCNN, self).__init__()
        
        self.input_channels = input_channels
        self.input_size = input_size
        self.latent_dim = latent_dim
        
        # 编码器
        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # 注意力模块
        # 学习特征图的通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(128, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(32, 128, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 计算卷积后的尺寸
        conv_size_h = input_size[0] // (2 ** 3)
        conv_size_w = input_size[1] // (2 ** 3)
        self.conv_output_dim = 128 * conv_size_h * conv_size_w
        
        # 全连接层
        self.fc_latent = nn.Sequential(
            nn.Linear(self.conv_output_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        # 编码
        features = self.encoder(x)
        
        # 通道注意力
        ca = self.channel_attention(features)
        features = features * ca
        
        # 空间注意力
        sa = self.spatial_attention(features)
        features = features * sa
        
        # 展平
        features = features.flatten(1)
        
        # 潜在空间
        features = self.fc_latent(features)
        
        return features
    
    def get_output_dim(self) -> int:
        return self.latent_dim


class MultiBranchCNN(nn.Module):
    """
    多分支CNN
    每个ROI类型有独立的CNN分支
    """
    
    def __init__(self,
                 roi_configs: Dict[str, Dict],
                 latent_dim: int = 256,
                 fusion_dim: int = 512,
                 dropout: float = 0.2,
                 share_weights: bool = False):
        """
        初始化多分支CNN
        
        参数:
            roi_configs: ROI配置字典，格式:
                {
                    'left_eye': {'input_channels': 1, 'input_size': (64, 64)},
                    'right_eye': {...},
                    'mouth': {...}
                }
            latent_dim: 每个分支的潜在维度
            fusion_dim: 融合后的特征维度
            dropout: Dropout比例
            share_weights: 是否共享权重（左眼和右眼共享）
        """
        super(MultiBranchCNN, self).__init__()
        
        self.roi_configs = roi_configs
        self.latent_dim = latent_dim
        self.fusion_dim = fusion_dim
        self.share_weights = share_weights
        
        # 创建CNN分支
        self.cnn_branches = nn.ModuleDict()
        
        # 如果共享权重，左眼和右眼使用同一个CNN
        if share_weights and 'left_eye' in roi_configs and 'right_eye' in roi_configs:
            # 创建共享的眼睛CNN
            eye_config = roi_configs['left_eye']
            shared_eye_cnn = AttentionCNN(
                input_channels=eye_config.get('input_channels', 1),
                input_size=eye_config.get('input_size', (64, 64)),
                latent_dim=latent_dim,
                dropout=dropout
            )
            self.cnn_branches['left_eye'] = shared_eye_cnn
            self.cnn_branches['right_eye'] = shared_eye_cnn
            
            # 处理其他ROI
            for roi_type, config in roi_configs.items():
                if roi_type not in ['left_eye', 'right_eye']:
                    self.cnn_branches[roi_type] = AttentionCNN(
                        input_channels=config.get('input_channels', 1),
                        input_size=config.get('input_size', (64, 64)),
                        latent_dim=latent_dim,
                        dropout=dropout
                    )
        else:
            # 每个ROI独立分支
            for roi_type, config in roi_configs.items():
                self.cnn_branches[roi_type] = AttentionCNN(
                    input_channels=config.get('input_channels', 1),
                    input_size=config.get('input_size', (64, 64)),
                    latent_dim=latent_dim,
                    dropout=dropout
                )
                
        # 计算融合层输入维度
        num_branches = len(roi_configs)
        fusion_input_dim = num_branches * latent_dim
        
        # 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, roi_tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        参数:
            roi_tensors: ROI张量字典，键为ROI类型
            
        返回:
            融合后的特征 (batch_size, fusion_dim)
        """
        branch_outputs = []
        
        # 按固定顺序处理ROI（确保一致性）
        for roi_type in sorted(self.roi_configs.keys()):
            if roi_type in roi_tensors:
                branch_out = self.cnn_branches[roi_type](roi_tensors[roi_type])
                branch_outputs.append(branch_out)
            else:
                # 缺失的ROI用零填充
                batch_size = list(roi_tensors.values())[0].shape[0] if roi_tensors else 1
                zero_tensor = torch.zeros(
                    batch_size, self.latent_dim,
                    device=next(self.parameters()).device
                )
                branch_outputs.append(zero_tensor)
                
        # 拼接所有分支输出
        concatenated = torch.cat(branch_outputs, dim=1)
        
        # 融合
        fused = self.fusion_layer(concatenated)
        
        return fused
    
    def get_output_dim(self) -> int:
        """
        获取输出维度
        """
        return self.fusion_dim


class CNNLSTMNetwork(nn.Module):
    """
    CNN-LSTM混合网络
    端到端疲劳检测模型
    """
    
    def __init__(self,
                 roi_configs: Dict[str, Dict],
                 cnn_latent_dim: int = 256,
                 cnn_fusion_dim: int = 512,
                 lstm_hidden_size: int = 256,
                 lstm_num_layers: int = 2,
                 lstm_dropout: float = 0.2,
                 num_classes: int = 4,
                 share_cnn_weights: bool = True,
                 bidirectional_lstm: bool = False):
        """
        初始化CNN-LSTM网络
        
        参数:
            roi_configs: ROI配置
            cnn_latent_dim: CNN潜在维度
            cnn_fusion_dim: CNN融合维度
            lstm_hidden_size: LSTM隐藏层大小
            lstm_num_layers: LSTM层数
            lstm_dropout: LSTM Dropout
            num_classes: 分类类别数
            share_cnn_weights: 是否共享CNN权重（双眼）
            bidirectional_lstm: 是否使用双向LSTM
        """
        super(CNNLSTMNetwork, self).__init__()
        
        self.roi_configs = roi_configs
        self.num_classes = num_classes
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers
        self.bidirectional_lstm = bidirectional_lstm
        
        # 多分支CNN
        self.multi_branch_cnn = MultiBranchCNN(
            roi_configs=roi_configs,
            latent_dim=cnn_latent_dim,
            fusion_dim=cnn_fusion_dim,
            share_weights=share_cnn_weights
        )
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=cnn_fusion_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=bidirectional_lstm
        )
        
        # LSTM输出维度
        lstm_output_dim = lstm_hidden_size * (2 if bidirectional_lstm else 1)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(lstm_output_dim, lstm_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(lstm_output_dim // 2, num_classes)
        )
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        """
        初始化权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.constant_(param.data, 0)
                        
    def forward_sequence(self,
                         sequence_roi_tensors: Dict[str, torch.Tensor],
                         hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple]:
        """
        处理序列（用于训练）
        
        参数:
            sequence_roi_tensors: 序列ROI张量
                格式: {roi_type: (batch_size, sequence_length, channels, height, width)}
            hidden: LSTM隐藏状态
            
        返回:
            (输出logits, 隐藏状态)
        """
        batch_size, seq_length = None, None
        
        # 获取维度信息
        for roi_type, tensor in sequence_roi_tensors.items():
            batch_size = tensor.shape[0]
            seq_length = tensor.shape[1]
            break
            
        # 重塑为 (batch_size * seq_length, channels, height, width)
        reshaped_rois = {}
        for roi_type, tensor in sequence_roi_tensors.items():
            # (batch_size, seq_length, c, h, w) -> (batch_size * seq_length, c, h, w)
            reshaped = tensor.reshape(-1, *tensor.shape[2:])
            reshaped_rois[roi_type] = reshaped
            
        # 通过CNN
        cnn_features = self.multi_branch_cnn(reshaped_rois)
        
        # 重塑回序列格式
        # (batch_size * seq_length, fusion_dim) -> (batch_size, seq_length, fusion_dim)
        cnn_features = cnn_features.reshape(batch_size, seq_length, -1)
        
        # 通过LSTM
        if hidden is None:
            lstm_out, hidden = self.lstm(cnn_features)
        else:
            lstm_out, hidden = self.lstm(cnn_features, hidden)
            
        # 取最后一个时间步的输出
        if self.bidirectional_lstm:
            # 双向LSTM：拼接前向最后和后向第一
            forward_out = lstm_out[:, -1, :self.lstm_hidden_size]
            backward_out = lstm_out[:, 0, self.lstm_hidden_size:]
            last_out = torch.cat([forward_out, backward_out], dim=1)
        else:
            # 单向LSTM：取最后一个时间步
            last_out = lstm_out[:, -1, :]
            
        # 分类
        logits = self.classifier(last_out)
        
        return logits, hidden
    
    def forward_step(self,
                     roi_tensors: Dict[str, torch.Tensor],
                     hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple]:
        """
        处理单步（用于实时推理）
        
        参数:
            roi_tensors: 当前帧的ROI张量
                格式: {roi_type: (batch_size, channels, height, width)}
            hidden: LSTM隐藏状态
            
        返回:
            (输出logits, 新的隐藏状态)
        """
        # 通过CNN
        cnn_features = self.multi_branch_cnn(roi_tensors)
        
        # 添加序列维度 (batch_size, 1, fusion_dim)
        cnn_features = cnn_features.unsqueeze(1)
        
        # 通过LSTM
        if hidden is None:
            lstm_out, hidden = self.lstm(cnn_features)
        else:
            lstm_out, hidden = self.lstm(cnn_features, hidden)
            
        # 取输出
        last_out = lstm_out[:, -1, :]
        
        # 分类
        logits = self.classifier(last_out)
        
        return logits, hidden
    
    def predict(self,
                sequence_roi_tensors: Dict[str, torch.Tensor],
                return_probs: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        预测（推理模式）
        
        参数:
            sequence_roi_tensors: 序列ROI张量
            return_probs: 是否返回概率
            
        返回:
            (预测类别, 概率分布)
        """
        self.eval()
        
        with torch.no_grad():
            logits, _ = self.forward_sequence(sequence_roi_tensors)
            
            if return_probs:
                probs = F.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                return predictions, probs
            else:
                predictions = torch.argmax(logits, dim=1)
                return predictions, None
                
    def get_config(self) -> Dict:
        """
        获取模型配置
        """
        return {
            'roi_configs': self.roi_configs,
            'num_classes': self.num_classes,
            'lstm_hidden_size': self.lstm_hidden_size,
            'lstm_num_layers': self.lstm_num_layers,
            'bidirectional_lstm': self.bidirectional_lstm,
            'model_type': 'CNNLSTMNetwork'
        }


class ModelManager:
    """
    CNN-LSTM模型管理器
    """
    
    def __init__(self,
                 model_dir: str = 'models',
                 device: str = None):
        """
        初始化模型管理器
        
        参数:
            model_dir: 模型目录
            device: 计算设备
        """
        self.model_dir = model_dir
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        os.makedirs(model_dir, exist_ok=True)
        
        self.model = None
        self.model_name = None
        
    def create_model(self,
                     roi_configs: Dict[str, Dict],
                     **kwargs) -> CNNLSTMNetwork:
        """
        创建新模型
        
        参数:
            roi_configs: ROI配置
            **kwargs: 其他模型参数
            
        返回:
            创建的模型
        """
        model = CNNLSTMNetwork(roi_configs=roi_configs, **kwargs)
        model = model.to(self.device)
        return model
    
    def save_model(self,
                   model: CNNLSTMNetwork,
                   model_name: str,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   epoch: int = 0,
                   metrics: Dict = None,
                   normalization_stats: Dict = None):
        """
        保存模型
        
        参数:
            model: 模型
            model_name: 模型名称
            optimizer: 优化器
            epoch: 当前epoch
            metrics: 评估指标
            normalization_stats: 归一化统计量
        """
        model_path = os.path.join(self.model_dir, f"{model_name}_end2end.pth")
        config_path = os.path.join(self.model_dir, f"{model_name}_end2end_config.json")
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'metrics': metrics or {},
            'normalization_stats': normalization_stats
        }
        
        if optimizer is not None:
            save_dict['optimizer_state_dict'] = optimizer.state_dict()
            
        # 保存
        torch.save(save_dict, model_path)
        
        # 保存配置
        config = model.get_config()
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
            
        print(f"[端到端模型] 已保存到: {model_path}")
        
    def load_model(self,
                   model_name: str) -> Tuple[CNNLSTMNetwork, Dict]:
        """
        加载模型
        
        参数:
            model_name: 模型名称
            
        返回:
            (模型, 额外信息)
        """
        model_path = os.path.join(self.model_dir, f"{model_name}_end2end.pth")
        config_path = os.path.join(self.model_dir, f"{model_name}_end2end_config.json")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
            
        # 加载配置
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:
            raise FileNotFoundError(f"模型配置不存在: {config_path}")
            
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 创建模型
        roi_configs = config.get('roi_configs', {})
        
        # 提取模型参数
        model_kwargs = {
            'lstm_hidden_size': config.get('lstm_hidden_size', 256),
            'lstm_num_layers': config.get('lstm_num_layers', 2),
            'num_classes': config.get('num_classes', 4),
            'bidirectional_lstm': config.get('bidirectional_lstm', False)
        }
        
        model = self.create_model(roi_configs=roi_configs, **model_kwargs)
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        # 额外信息
        extra_info = {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {}),
            'normalization_stats': checkpoint.get('normalization_stats'),
            'config': config
        }
        
        self.model = model
        self.model_name = model_name
        
        print(f"[端到端模型] 已加载: {model_name}")
        
        return model, extra_info


# 辅助函数：创建默认ROI配置
def create_default_roi_config(input_channels: int = 1) -> Dict[str, Dict]:
    """
    创建默认ROI配置
    
    参数:
        input_channels: 输入通道数（1为灰度）
        
    返回:
        ROI配置字典
    """
    return {
        'left_eye': {
            'input_channels': input_channels,
            'input_size': (64, 64)
        },
        'right_eye': {
            'input_channels': input_channels,
            'input_size': (64, 64)
        },
        'mouth': {
            'input_channels': input_channels,
            'input_size': (96, 64)
        }
    }
