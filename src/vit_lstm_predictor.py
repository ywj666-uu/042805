"""
ViT-LSTM时序预测模型
替代光流跟踪，利用红外图像中的微弱热辐射变化，预测眼睑运动的时空特征

核心思想：
1. Vision Transformer (ViT) 提取空间特征
2. LSTM 建模时序关系
3. 注意力机制捕捉重要的时空特征
4. 预测眼睑运动状态（睁眼、闭眼、眨眼）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque
import os
import time
import numpy as np


class EyeMotionState(Enum):
    """
    眼睛运动状态
    """
    UNKNOWN = 'unknown'
    OPEN = 'open'                    # 睁眼
    CLOSED = 'closed'                # 闭眼
    BLINKING = 'blinking'            # 眨眼中
    PARTIALLY_OPEN = 'partially_open'  # 半睁


@dataclass
class ViTLPrediction:
    """
    ViT-LSTM预测结果
    """
    # 状态预测
    predicted_state: EyeMotionState = EyeMotionState.UNKNOWN
    state_confidence: float = 0.0
    
    # 睁开程度
    eye_openness: float = 0.5        # 0.0-1.0
    
    # 运动预测
    motion_intensity: float = 0.0    # 运动强度
    is_blinking: bool = False         # 是否在眨眼
    blink_confidence: float = 0.0
    
    # 时序特征
    temporal_features: torch.Tensor = None
    
    # 注意力权重
    attention_weights: torch.Tensor = None
    
    # 元数据
    timestamp: float = 0.0
    inference_time: float = 0.0


class PatchEmbedding(nn.Module):
    """
    图像Patch嵌入
    将图像分割为Patch并嵌入
    """
    
    def __init__(self,
                 img_size: int = 64,
                 patch_size: int = 8,
                 in_channels: int = 1,
                 embed_dim: int = 256):
        """
        初始化Patch嵌入
        
        参数:
            img_size: 图像大小
            patch_size: Patch大小
            in_channels: 输入通道数
            embed_dim: 嵌入维度
        """
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # 投影层
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入图像 (batch_size, in_channels, img_size, img_size)
            
        返回:
            Patch嵌入 (batch_size, n_patches, embed_dim)
        """
        # (batch_size, in_channels, img_size, img_size) ->
        # (batch_size, embed_dim, n_patches_h, n_patches_w) ->
        # (batch_size, embed_dim, n_patches) ->
        # (batch_size, n_patches, embed_dim)
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        
        return x


class MultiHeadAttention(nn.Module):
    """
    多头注意力
    """
    
    def __init__(self,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        初始化多头注意力
        
        参数:
            embed_dim: 嵌入维度
            num_heads: 头数
            dropout: Dropout率
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim必须能被num_heads整除"
        
        # 线性投影
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        
    def forward(self,
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            query: Query (batch_size, n_patches, embed_dim)
            key: Key
            value: Value
            mask: 注意力掩码
            
        返回:
            (输出, 注意力权重)
        """
        batch_size = query.shape[0]
        
        # 线性投影
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)
        
        # 分割为多头
        # (batch_size, n_patches, embed_dim) ->
        # (batch_size, num_heads, n_patches, head_dim)
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        # (batch_size, num_heads, n_patches, n_patches)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        # 应用掩码
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
            
        # 计算注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 计算输出
        # (batch_size, num_heads, n_patches, head_dim)
        out = torch.matmul(attn_weights, V)
        
        # 合并头
        # (batch_size, n_patches, embed_dim)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)
        
        # 输出投影
        out = self.out_proj(out)
        out = self.dropout(out)
        
        return out, attn_weights


class TransformerBlock(nn.Module):
    """
    Transformer块
    """
    
    def __init__(self,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        """
        初始化Transformer块
        
        参数:
            embed_dim: 嵌入维度
            num_heads: 头数
            mlp_ratio: MLP扩展比例
            dropout: Dropout率
        """
        super().__init__()
        
        # 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # 多头注意力
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 层归一化
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # MLP
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self,
                x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            x: 输入张量
            mask: 注意力掩码
            
        返回:
            (输出, 注意力权重)
        """
        # 注意力 + 残差连接
        attn_out, attn_weights = self.attn(
            self.norm1(x),
            self.norm1(x),
            self.norm1(x),
            mask
        )
        x = x + attn_out
        
        # MLP + 残差连接
        x = x + self.mlp(self.norm2(x))
        
        return x, attn_weights


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT)
    用于提取眼部图像的空间特征
    """
    
    def __init__(self,
                 img_size: int = 64,
                 patch_size: int = 8,
                 in_channels: int = 1,
                 embed_dim: int = 256,
                 depth: int = 6,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 num_classes: int = None):
        """
        初始化Vision Transformer
        
        参数:
            img_size: 图像大小
            patch_size: Patch大小
            in_channels: 输入通道数
            embed_dim: 嵌入维度
            depth: Transformer层数
            num_heads: 注意力头数
            mlp_ratio: MLP扩展比例
            dropout: Dropout率
            num_classes: 分类数（可选）
        """
        super().__init__()
        
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.depth = depth
        
        # Patch嵌入
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )
        
        n_patches = self.patch_embed.n_patches
        
        # 位置嵌入
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Dropout
        self.pos_drop = nn.Dropout(dropout)
        
        # Transformer块
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            ) for _ in range(depth)
        ])
        
        # 层归一化
        self.norm = nn.LayerNorm(embed_dim)
        
        # 分类头（可选）
        self.num_classes = num_classes
        if num_classes is not None:
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            self.head = None
            
        # 初始化权重
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self._init_weights()
        
    def _init_weights(self):
        """
        初始化权重
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
                
    def forward(self,
                x: torch.Tensor,
                return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        
        参数:
            x: 输入图像 (batch_size, in_channels, img_size, img_size)
            return_attention: 是否返回注意力权重
            
        返回:
            (特征, 注意力权重)
        """
        batch_size = x.shape[0]
        
        # Patch嵌入
        x = self.patch_embed(x)
        
        # 添加分类token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 添加位置嵌入
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # 通过Transformer块
        attention_weights = []
        for block in self.blocks:
            x, attn = block(x)
            if return_attention:
                attention_weights.append(attn)
                
        # 层归一化
        x = self.norm(x)
        
        # 提取分类token的特征
        cls_features = x[:, 0]
        
        # 分类（可选）
        if self.head is not None:
            cls_features = self.head(cls_features)
            
        # 合并注意力权重
        if return_attention and attention_weights:
            # 取最后一层的注意力权重
            final_attn = attention_weights[-1]
        else:
            final_attn = None
            
        return cls_features, final_attn
        
    def get_patch_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取Patch特征（用于可视化）
        
        参数:
            x: 输入图像
            
        返回:
            Patch特征
        """
        batch_size = x.shape[0]
        
        # Patch嵌入
        x = self.patch_embed(x)
        
        # 添加分类token和位置嵌入
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # 通过Transformer块
        for block in self.blocks:
            x, _ = block(x)
            
        # 层归一化
        x = self.norm(x)
        
        # 返回所有Patch的特征（包括分类token）
        return x


class ViTLSTMNetwork(nn.Module):
    """
    ViT-LSTM网络
    整合Vision Transformer和LSTM，进行时序预测
    """
    
    def __init__(self,
                 # ViT参数
                 img_size: int = 64,
                 patch_size: int = 8,
                 in_channels: int = 1,
                 vit_embed_dim: int = 256,
                 vit_depth: int = 4,
                 vit_num_heads: int = 8,
                 
                 # LSTM参数
                 lstm_hidden_size: int = 256,
                 lstm_num_layers: int = 2,
                 lstm_dropout: float = 0.2,
                 bidirectional: bool = False,
                 
                 # 分类参数
                 num_classes: int = 4,  # UNKNOWN, OPEN, CLOSED, BLINKING
                 
                 # 其他
                 dropout: float = 0.1):
        """
        初始化ViT-LSTM网络
        
        参数:
            img_size: 图像大小
            patch_size: Patch大小
            in_channels: 输入通道数
            vit_embed_dim: ViT嵌入维度
            vit_depth: ViT深度
            vit_num_heads: ViT注意力头数
            lstm_hidden_size: LSTM隐藏层大小
            lstm_num_layers: LSTM层数
            lstm_dropout: LSTM Dropout
            bidirectional: 是否双向LSTM
            num_classes: 分类数
            dropout: 通用Dropout
        """
        super().__init__()
        
        # ViT编码器
        self.vit = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=vit_embed_dim,
            depth=vit_depth,
            num_heads=vit_num_heads,
            dropout=dropout,
            num_classes=None  # 不使用ViT的分类头
        )
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=vit_embed_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 双向LSTM的隐藏层大小翻倍
        lstm_output_size = lstm_hidden_size * 2 if bidirectional else lstm_hidden_size
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size // 2, num_classes)
        )
        
        # 睁开程度回归头
        self.openness_regressor = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size // 2, 1),
            nn.Sigmoid()  # 输出0-1
        )
        
        # 眨眼检测头
        self.blink_detector = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size // 2, 1),
            nn.Sigmoid()
        )
        
        # 存储参数
        self.vit_embed_dim = vit_embed_dim
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers
        self.bidirectional = bidirectional
        self.num_classes = num_classes
        
    def forward_sequence(self,
                          x: torch.Tensor,
                          hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Dict]:
        """
        前向传播（序列模式，用于训练）
        
        参数:
            x: 输入序列 (batch_size, seq_length, in_channels, img_size, img_size)
            hidden: 初始隐藏状态
            
        返回:
            (分类logits, 输出字典)
        """
        batch_size, seq_length, channels, h, w = x.shape
        
        # 重塑为 (batch_size * seq_length, channels, h, w)
        x_reshaped = x.reshape(batch_size * seq_length, channels, h, w)
        
        # 通过ViT提取特征
        vit_features, attn_weights = self.vit(x_reshaped, return_attention=True)
        
        # 重塑回序列格式 (batch_size, seq_length, vit_embed_dim)
        vit_features = vit_features.reshape(batch_size, seq_length, -1)
        
        # 通过LSTM
        if hidden is None:
            lstm_out, (h_n, c_n) = self.lstm(vit_features)
        else:
            lstm_out, (h_n, c_n) = self.lstm(vit_features, hidden)
            
        # 取最后一个时间步的输出
        last_out = lstm_out[:, -1, :]
        
        # 分类
        logits = self.classifier(last_out)
        
        # 睁开程度回归
        openness = self.openness_regressor(last_out).squeeze(-1)
        
        # 眨眼检测
        blink_prob = self.blink_detector(last_out).squeeze(-1)
        
        # 构建输出字典
        outputs = {
            'logits': logits,
            'openness': openness,
            'blink_prob': blink_prob,
            'lstm_out': lstm_out,
            'vit_features': vit_features,
            'attention_weights': attn_weights,
            'hidden': (h_n, c_n)
        }
        
        return logits, outputs
        
    def forward_step(self,
                     x: torch.Tensor,
                     hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Dict]:
        """
        前向传播（单步模式，用于推理）
        
        参数:
            x: 输入单帧 (batch_size, in_channels, img_size, img_size)
            hidden: 隐藏状态
            
        返回:
            (分类logits, 输出字典)
        """
        batch_size = x.shape[0]
        
        # 通过ViT提取特征
        vit_features, attn_weights = self.vit(x, return_attention=True)
        
        # 添加序列维度 (batch_size, 1, vit_embed_dim)
        vit_features = vit_features.unsqueeze(1)
        
        # 通过LSTM单步
        if hidden is None:
            lstm_out, (h_n, c_n) = self.lstm(vit_features)
        else:
            lstm_out, (h_n, c_n) = self.lstm(vit_features, hidden)
            
        # 取输出
        out = lstm_out[:, -1, :]
        
        # 分类
        logits = self.classifier(out)
        
        # 睁开程度
        openness = self.openness_regressor(out).squeeze(-1)
        
        # 眨眼检测
        blink_prob = self.blink_detector(out).squeeze(-1)
        
        # 构建输出字典
        outputs = {
            'logits': logits,
            'openness': openness.item() if batch_size == 1 else openness,
            'blink_prob': blink_prob.item() if batch_size == 1 else blink_prob,
            'lstm_out': lstm_out,
            'vit_features': vit_features,
            'attention_weights': attn_weights,
            'hidden': (h_n, c_n)
        }
        
        return logits, outputs


class ViTLSTMPredictor:
    """
    ViT-LSTM预测器
    用于实时推理
    """
    
    # 状态映射
    STATE_MAPPING = {
        0: EyeMotionState.UNKNOWN,
        1: EyeMotionState.OPEN,
        2: EyeMotionState.CLOSED,
        3: EyeMotionState.BLINKING
    }
    
    def __init__(self,
                 model: ViTLSTMNetwork = None,
                 model_path: str = None,
                 device: str = None,
                 sequence_length: int = 16,
                 img_size: int = 64):
        """
        初始化预测器
        
        参数:
            model: 预训练模型
            model_path: 模型路径
            device: 计算设备
            sequence_length: 序列长度
            img_size: 图像大小
        """
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.sequence_length = sequence_length
        self.img_size = img_size
        
        # 模型
        if model is not None:
            self.model = model.to(self.device)
        else:
            # 创建默认模型
            self.model = ViTLSTMNetwork(
                img_size=img_size,
                in_channels=1,
                vit_embed_dim=256,
                vit_depth=4,
                vit_num_heads=8,
                lstm_hidden_size=256,
                lstm_num_layers=2,
                num_classes=4
            ).to(self.device)
            
        # 加载模型
        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
            
        # 评估模式
        self.model.eval()
        
        # 状态缓冲
        self._frame_buffer: deque = deque(maxlen=sequence_length)
        self._hidden_state = None
        
        # 平滑因子
        self._openness_smooth = 0.5
        self._smoothed_openness = 0.5
        
        # 历史记录
        self._prediction_history: deque = deque(maxlen=100)
        
        print(f"[ViT-LSTM预测器] 初始化完成，设备: {self.device}")
        
    def _load_model(self, model_path: str):
        """
        加载模型
        """
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 加载模型权重
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
                
            print(f"[ViT-LSTM预测器] 模型已加载: {model_path}")
        except Exception as e:
            print(f"[ViT-LSTM预测器] 模型加载失败: {e}")
            
    def preprocess_frame(self,
                          eye_roi: np.ndarray,
                          grayscale: bool = True,
                          normalize: bool = True) -> torch.Tensor:
        """
        预处理帧
        
        参数:
            eye_roi: 眼睛ROI图像
            grayscale: 是否转换为灰度
            normalize: 是否归一化
            
        返回:
            预处理后的张量
        """
        if eye_roi is None or eye_roi.size == 0:
            return None
            
        # 确保是灰度图
        if grayscale and len(eye_roi.shape) == 3:
            gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_roi.copy() if len(eye_roi.shape) == 2 else eye_roi[:, :, 0]
            
        # 调整大小
        if gray.shape[:2] != (self.img_size, self.img_size):
            gray = cv2.resize(gray, (self.img_size, self.img_size))
            
        # 转换为tensor
        tensor = torch.from_numpy(gray).float()
        
        # 归一化
        if normalize:
            tensor = tensor / 255.0
            tensor = (tensor - 0.5) / 0.5  # 到 [-1, 1]
            
        # 添加通道和批次维度
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        
        return tensor
        
    def predict(self,
                eye_roi: np.ndarray,
                use_sequence: bool = False) -> ViTLPrediction:
        """
        预测单帧
        
        参数:
            eye_roi: 眼睛ROI图像
            use_sequence: 是否使用序列模式
            
        返回:
            预测结果
        """
        start_time = time.time()
        
        # 预处理
        frame_tensor = self.preprocess_frame(eye_roi)
        if frame_tensor is None:
            return ViTLPrediction(
                predicted_state=EyeMotionState.UNKNOWN,
                state_confidence=0.0,
                eye_openness=0.5,
                timestamp=time.time()
            )
            
        # 添加到缓冲区
        self._frame_buffer.append(frame_tensor)
        
        with torch.no_grad():
            # 移动到设备
            frame_tensor = frame_tensor.to(self.device)
            
            if use_sequence and len(self._frame_buffer) >= self.sequence_length:
                # 序列模式
                sequence = torch.cat(list(self._frame_buffer), dim=0)
                sequence = sequence.unsqueeze(0)  # (1, seq_len, 1, H, W)
                sequence = sequence.to(self.device)
                
                logits, outputs = self.model.forward_sequence(sequence, self._hidden_state)
                self._hidden_state = outputs['hidden']
            else:
                # 单步模式
                logits, outputs = self.model.forward_step(frame_tensor, self._hidden_state)
                self._hidden_state = outputs['hidden']
                
            # 计算概率
            probs = F.softmax(logits, dim=-1)
            
            # 获取预测
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_class].item()
            
            # 映射状态
            predicted_state = self.STATE_MAPPING.get(pred_class, EyeMotionState.UNKNOWN)
            
            # 睁开程度
            openness = outputs.get('openness', 0.5)
            if isinstance(openness, torch.Tensor):
                openness = openness.item()
                
            # 平滑处理
            self._smoothed_openness = (
                self._openness_smooth * self._smoothed_openness +
                (1 - self._openness_smooth) * openness
            )
            
            # 眨眼检测
            blink_prob = outputs.get('blink_prob', 0.0)
            if isinstance(blink_prob, torch.Tensor):
                blink_prob = blink_prob.item()
                
            is_blinking = predicted_state == EyeMotionState.BLINKING or blink_prob > 0.5
            
            # 运动强度（从LSTM输出估计）
            lstm_out = outputs.get('lstm_out')
            if lstm_out is not None:
                motion_intensity = float(torch.mean(torch.abs(lstm_out)).item())
            else:
                motion_intensity = 0.0
                
        # 推理时间
        inference_time = time.time() - start_time
        
        # 构建结果
        result = ViTLPrediction(
            predicted_state=predicted_state,
            state_confidence=confidence,
            eye_openness=self._smoothed_openness,
            motion_intensity=motion_intensity,
            is_blinking=is_blinking,
            blink_confidence=blink_prob,
            temporal_features=outputs.get('lstm_out'),
            attention_weights=outputs.get('attention_weights'),
            timestamp=time.time(),
            inference_time=inference_time
        )
        
        # 记录历史
        self._prediction_history.append({
            'timestamp': time.time(),
            'state': predicted_state.value,
            'openness': self._smoothed_openness,
            'is_blinking': is_blinking
        })
        
        return result
        
    def get_history_stats(self) -> Dict:
        """
        获取历史统计
        
        返回:
            统计字典
        """
        if len(self._prediction_history) == 0:
            return {
                'total_predictions': 0,
                'avg_openness': 0.5,
                'blink_count': 0,
                'state_distribution': {}
            }
            
        # 统计
        openness_values = [h['openness'] for h in self._prediction_history]
        blink_count = sum(1 for h in self._prediction_history if h['is_blinking'])
        
        # 状态分布
        state_counts = {}
        for h in self._prediction_history:
            state = h['state']
            state_counts[state] = state_counts.get(state, 0) + 1
            
        return {
            'total_predictions': len(self._prediction_history),
            'avg_openness': float(np.mean(openness_values)) if NUMPY_AVAILABLE else sum(openness_values)/len(openness_values),
            'blink_count': blink_count,
            'state_distribution': state_counts
        }
        
    def reset(self):
        """
        重置状态
        """
        self._frame_buffer.clear()
        self._hidden_state = None
        self._smoothed_openness = 0.5
        self._prediction_history.clear()
        print("[ViT-LSTM预测器] 状态已重置")


class LightweightMotionPredictor:
    """
    轻量级运动预测器
    没有预训练模型时的替代方案
    基于传统方法预测运动
    """
    
    def __init__(self,
                 img_size: int = 64,
                 history_length: int = 10):
        """
        初始化轻量级预测器
        
        参数:
            img_size: 图像大小
            history_length: 历史长度
        """
        self.img_size = img_size
        self.history_length = history_length
        
        # 历史帧
        self._frame_history: deque = deque(maxlen=history_length)
        
        # 光流参数
        self._lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        self._feature_params = dict(
            maxCorners=30,
            qualityLevel=0.1,
            minDistance=5,
            blockSize=7
        )
        
        # 历史点
        self._prev_gray = None
        self._prev_points = None
        
        # 平滑
        self._openness_smooth = 0.7
        self._smoothed_openness = 0.5
        
        print("[轻量级运动预测器] 初始化完成")
        
    def predict(self, eye_roi: np.ndarray) -> ViTLPrediction:
        """
        预测
        
        参数:
            eye_roi: 眼睛ROI
            
        返回:
            预测结果
        """
        start_time = time.time()
        
        if eye_roi is None or eye_roi.size == 0:
            return ViTLPrediction(
                predicted_state=EyeMotionState.UNKNOWN,
                eye_openness=0.5,
                timestamp=time.time()
            )
            
        # 预处理
        if len(eye_roi.shape) == 3:
            gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_roi.copy()
            
        if gray.shape[:2] != (self.img_size, self.img_size):
            gray = cv2.resize(gray, (self.img_size, self.img_size))
            
        # 添加到历史
        self._frame_history.append(gray.copy())
        
        # 简单的睁开程度估计（基于亮度和对比度）
        # 睁开的眼睛通常有较高对比度（瞳孔、虹膜等）
        # 闭合的眼睛对比度较低
        
        # 1. 对比度估计
        contrast = np.std(gray)
        
        # 2. 平均亮度
        brightness = np.mean(gray)
        
        # 3. 边缘密度
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / gray.size
        
        # 综合睁开程度
        # 高对比度 + 高边缘密度 = 睁开的眼睛
        openness = (
            min(contrast / 50.0, 1.0) * 0.4 +
            min(edge_density * 20.0, 1.0) * 0.4 +
            min(brightness / 200.0, 1.0) * 0.2
        )
        
        # 光流运动检测
        motion_intensity = 0.0
        is_blinking = False
        
        if self._prev_gray is not None:
            # 检测特征点
            if self._prev_points is None or len(self._prev_points) < 5:
                self._prev_points = cv2.goodFeaturesToTrack(
                    self._prev_gray,
                    mask=None,
                    **self._feature_params
                )
                
            if self._prev_points is not None:
                # 计算光流
                new_points, status, err = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray,
                    gray,
                    self._prev_points,
                    None,
                    **self._lk_params
                )
                
                if new_points is not None and status is not None:
                    # 筛选有效点
                    good_new = new_points[status == 1]
                    good_old = self._prev_points[status == 1]
                    
                    if len(good_new) > 0 and len(good_old) > 0:
                        # 计算运动
                        motion = good_new - good_old
                        motion_magnitudes = np.sqrt(motion[:, 0]**2 + motion[:, 1]**2)
                        motion_intensity = float(np.mean(motion_magnitudes))
                        
                        # 垂直运动占比（眨眼通常是垂直的）
                        vertical_motion = np.mean(np.abs(motion[:, 1]))
                        horizontal_motion = np.mean(np.abs(motion[:, 0]))
                        
                        if horizontal_motion > 0:
                            vertical_ratio = vertical_motion / (horizontal_motion + 1e-6)
                            
                            # 高垂直比率可能是眨眼
                            if vertical_ratio > 2.0 and motion_intensity > 0.5:
                                is_blinking = True
                                
                    # 更新点
                    if len(good_new) >= 5:
                        self._prev_points = good_new.reshape(-1, 1, 2)
                        
        # 更新前一帧
        self._prev_gray = gray.copy()
        
        # 平滑处理
        self._smoothed_openness = (
            self._openness_smooth * self._smoothed_openness +
            (1 - self._openness_smooth) * openness
        )
        
        # 确定状态
        if is_blinking:
            predicted_state = EyeMotionState.BLINKING
            confidence = 0.6
        elif self._smoothed_openness > 0.6:
            predicted_state = EyeMotionState.OPEN
            confidence = 0.7
        elif self._smoothed_openness > 0.3:
            predicted_state = EyeMotionState.PARTIALLY_OPEN
            confidence = 0.6
        else:
            predicted_state = EyeMotionState.CLOSED
            confidence = 0.7
            
        inference_time = time.time() - start_time
        
        return ViTLPrediction(
            predicted_state=predicted_state,
            state_confidence=confidence,
            eye_openness=self._smoothed_openness,
            motion_intensity=motion_intensity,
            is_blinking=is_blinking,
            blink_confidence=0.8 if is_blinking else 0.2,
            timestamp=time.time(),
            inference_time=inference_time
        )
        
    def reset(self):
        """
        重置
        """
        self._frame_history.clear()
        self._prev_gray = None
        self._prev_points = None
        self._smoothed_openness = 0.5


# 导入cv2和numpy（放在文件末尾避免循环导入问题）
import cv2

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
