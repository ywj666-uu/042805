"""
Cross-Attention多光谱融合模块
Cross-Attention Multi-Spectral Fusion Module

核心思想：
1. 双流ViT编码器：分别处理可见光和NIR图像
2. Cross-Attention机制：两路特征相互关注
3. 动态融合权重：根据光照条件自动调整
   - 强光下：侧重NIR热辐射特征
   - 暗光下：侧重可见光纹理特征
4. 多尺度融合：不同层次特征融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
import math

# 导入子模块
from src.dual_spectral_input import IlluminationCondition


@dataclass
class FusionFeatures:
    """
    融合特征
    """
    # 单模态特征
    visible_features: torch.Tensor = None
    nir_features: torch.Tensor = None
    
    # Cross-Attention特征
    visible_attended_by_nir: torch.Tensor = None  # NIR关注可见光
    nir_attended_by_visible: torch.Tensor = None  # 可见光关注NIR
    
    # 融合特征
    fused_features: torch.Tensor = None
    
    # 注意力权重
    cross_attention_weights: torch.Tensor = None
    fusion_weights: Tuple[float, float] = None  # (可见光权重, NIR权重)
    
    # 光照条件
    illumination: IlluminationCondition = IlluminationCondition.NORMAL


class CrossAttention(nn.Module):
    """
    交叉注意力模块
    让一个模态的特征关注另一个模态的特征
    """
    
    def __init__(self,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        初始化交叉注意力
        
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
        
        # 投影层
        # Query来自源模态，Key和Value来自目标模态
        self.q_proj = nn.Linear(embed_dim, embed_dim)  # 源模态作为Query
        self.k_proj = nn.Linear(embed_dim, embed_dim)  # 目标模态作为Key
        self.v_proj = nn.Linear(embed_dim, embed_dim)  # 目标模态作为Value
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        
    def forward(self,
                source_features: torch.Tensor,
                target_features: torch.Tensor,
                source_mask: Optional[torch.Tensor] = None,
                target_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            source_features: 源模态特征 (batch_size, n_patches, embed_dim)
                           Query来自这里
            target_features: 目标模态特征 (batch_size, n_patches, embed_dim)
                           Key和Value来自这里
            source_mask: 源模态掩码
            target_mask: 目标模态掩码
            
        返回:
            (输出特征, 注意力权重)
        """
        batch_size = source_features.shape[0]
        
        # 线性投影
        Q = self.q_proj(source_features)  # Query: 源模态
        K = self.k_proj(target_features)  # Key: 目标模态
        V = self.v_proj(target_features)  # Value: 目标模态
        
        # 分割为多头
        # (batch_size, n_patches, embed_dim) ->
        # (batch_size, num_heads, n_patches, head_dim)
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        # (batch_size, num_heads, n_source_patches, n_target_patches)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        # 应用掩码
        if target_mask is not None:
            attn_scores = attn_scores.masked_fill(target_mask == 0, float('-inf'))
            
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


class CrossAttentionTransformerBlock(nn.Module):
    """
    交叉注意力Transformer块
    包含自注意力 + 交叉注意力 + MLP
    """
    
    def __init__(self,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        """
        初始化交叉注意力Transformer块
        
        参数:
            embed_dim: 嵌入维度
            num_heads: 头数
            mlp_ratio: MLP扩展比例
            dropout: Dropout率
        """
        super().__init__()
        
        # 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        
        # 多头自注意力（处理自身模态）
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 交叉注意力（处理另一模态）
        self.cross_attn = CrossAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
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
                current_features: torch.Tensor,
                other_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            current_features: 当前模态特征 (batch_size, n_patches, embed_dim)
            other_features: 另一模态特征 (batch_size, n_patches, embed_dim)
            
        返回:
            (输出特征, 交叉注意力权重)
        """
        # 1. 自注意力（处理自身模态）
        normed_current = self.norm1(current_features)
        self_attn_out, _ = self.self_attn(
            normed_current, normed_current, normed_current
        )
        x = current_features + self_attn_out
        
        # 2. 交叉注意力（关注另一模态）
        normed_x = self.norm2(x)
        normed_other = self.norm2(other_features)
        cross_attn_out, cross_attn_weights = self.cross_attn(
            source_features=normed_x,      # Query来自当前模态
            target_features=normed_other   # Key/Value来自另一模态
        )
        x = x + cross_attn_out
        
        # 3. MLP
        normed_x = self.norm3(x)
        mlp_out = self.mlp(normed_x)
        x = x + mlp_out
        
        return x, cross_attn_weights


class DualStreamViT(nn.Module):
    """
    双流Vision Transformer
    分别处理可见光和NIR图像，通过Cross-Attention融合
    """
    
    def __init__(self,
                 img_size: int = 64,
                 patch_size: int = 8,
                 in_channels: int = 1,
                 embed_dim: int = 256,
                 depth: int = 4,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 use_cross_attention: bool = True):
        """
        初始化双流ViT
        
        参数:
            img_size: 图像大小
            patch_size: Patch大小
            in_channels: 输入通道数
            embed_dim: 嵌入维度
            depth: Transformer层数
            num_heads: 注意力头数
            mlp_ratio: MLP扩展比例
            dropout: Dropout率
            use_cross_attention: 是否使用交叉注意力
        """
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.use_cross_attention = use_cross_attention
        
        # 计算Patch数量
        self.n_patches = (img_size // patch_size) ** 2
        
        # ========== 共享组件 ==========
        # Patch嵌入（两个模态共享，因为都是单通道灰度图）
        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
        # 位置嵌入（两个模态共享）
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Dropout
        self.pos_drop = nn.Dropout(dropout)
        
        # ========== 模态特定组件 ==========
        # 自注意力Transformer块（前几层只用自注意力）
        self.visible_self_blocks = nn.ModuleList([
            self._create_transformer_block(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth // 2)
        ])
        
        self.nir_self_blocks = nn.ModuleList([
            self._create_transformer_block(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth // 2)
        ])
        
        # 交叉注意力Transformer块（后几层使用交叉注意力）
        if use_cross_attention:
            self.visible_cross_blocks = nn.ModuleList([
                CrossAttentionTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth - depth // 2)
            ])
            
            self.nir_cross_blocks = nn.ModuleList([
                CrossAttentionTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth - depth // 2)
            ])
        else:
            # 不使用交叉注意力，继续使用自注意力
            self.visible_cross_blocks = nn.ModuleList([
                self._create_transformer_block(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth - depth // 2)
            ])
            
            self.nir_cross_blocks = nn.ModuleList([
                self._create_transformer_block(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth - depth // 2)
            ])
            
        # 层归一化
        self.visible_norm = nn.LayerNorm(embed_dim)
        self.nir_norm = nn.LayerNorm(embed_dim)
        
        # 初始化权重
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
    def _create_transformer_block(self,
                                    embed_dim: int,
                                    num_heads: int,
                                    mlp_ratio: float,
                                    dropout: float) -> nn.Module:
        """
        创建标准Transformer块（只有自注意力）
        """
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        
        return nn.Sequential(
            # 自注意力
            nn.LayerNorm(embed_dim),
            nn.MultiheadAttention(embed_dim, num_heads, dropout, batch_first=True),
            # MLP
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def _forward_self_block(self,
                             block: nn.Module,
                             x: torch.Tensor) -> torch.Tensor:
        """
        前向传播自注意力块
        """
        # 块结构: LayerNorm -> Attention -> LayerNorm -> MLP
        # 手动处理残差连接
        
        # 自注意力
        normed_x = block[0](x)
        attn_out, _ = block[1](normed_x, normed_x, normed_x)
        x = x + attn_out
        
        # MLP
        normed_x = block[2](x)
        mlp_out = block[3](normed_x)  # Linear
        mlp_out = block[4](mlp_out)  # GELU
        mlp_out = block[5](mlp_out)  # Dropout
        mlp_out = block[6](mlp_out)  # Linear
        mlp_out = block[7](mlp_out)  # Dropout
        x = x + mlp_out
        
        return x
        
    def forward(self,
                visible_image: torch.Tensor,
                nir_image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        前向传播
        
        参数:
            visible_image: 可见光图像 (batch_size, 1, img_size, img_size)
            nir_image: NIR图像 (batch_size, 1, img_size, img_size)
            
        返回:
            (可见光特征, NIR特征, 交叉注意力权重列表)
        """
        batch_size = visible_image.shape[0] if visible_image is not None else nir_image.shape[0]
        
        # 处理可见光图像
        visible_features = None
        if visible_image is not None:
            # Patch嵌入
            visible_patches = self.patch_embed(visible_image)
            visible_patches = visible_patches.flatten(2).transpose(1, 2)  # (B, n_patches, D)
            
            # 添加分类token和位置嵌入
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            visible_features = torch.cat((cls_tokens, visible_patches), dim=1)
            visible_features = visible_features + self.pos_embed
            visible_features = self.pos_drop(visible_features)
            
        # 处理NIR图像
        nir_features = None
        if nir_image is not None:
            # Patch嵌入
            nir_patches = self.patch_embed(nir_image)
            nir_patches = nir_patches.flatten(2).transpose(1, 2)
            
            # 添加分类token和位置嵌入
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            nir_features = torch.cat((cls_tokens, nir_patches), dim=1)
            nir_features = nir_features + self.pos_embed
            nir_features = self.pos_drop(nir_features)
            
        # 如果只有一个模态，简化处理
        if visible_features is None:
            for block in self.nir_self_blocks:
                nir_features = self._forward_self_block(block, nir_features)
            for block in self.nir_cross_blocks:
                if isinstance(block, CrossAttentionTransformerBlock):
                    # 没有可见光，只用自注意力部分
                    nir_features = self._forward_self_block_cross(block, nir_features)
                else:
                    nir_features = self._forward_self_block(block, nir_features)
            nir_features = self.nir_norm(nir_features)
            return None, nir_features[:, 0], []
            
        if nir_features is None:
            for block in self.visible_self_blocks:
                visible_features = self._forward_self_block(block, visible_features)
            for block in self.visible_cross_blocks:
                if isinstance(block, CrossAttentionTransformerBlock):
                    visible_features = self._forward_self_block_cross(block, visible_features)
                else:
                    visible_features = self._forward_self_block(block, visible_features)
            visible_features = self.visible_norm(visible_features)
            return visible_features[:, 0], None, []
            
        # ========== 双模态处理 ==========
        
        # 前几层：仅自注意力
        for vis_block, nir_block in zip(self.visible_self_blocks, self.nir_self_blocks):
            visible_features = self._forward_self_block(vis_block, visible_features)
            nir_features = self._forward_self_block(nir_block, nir_features)
            
        # 后几层：交叉注意力
        cross_attention_weights = []
        
        if self.use_cross_attention:
            for vis_cross_block, nir_cross_block in zip(self.visible_cross_blocks, self.nir_cross_blocks):
                # 可见光特征关注NIR特征
                visible_features, vis_attn = vis_cross_block(
                    current_features=visible_features,
                    other_features=nir_features
                )
                
                # NIR特征关注可见光特征
                nir_features, nir_attn = nir_cross_block(
                    current_features=nir_features,
                    other_features=visible_features
                )
                
                cross_attention_weights.append(vis_attn)
                cross_attention_weights.append(nir_attn)
        else:
            # 不使用交叉注意力
            for vis_block, nir_block in zip(self.visible_cross_blocks, self.nir_cross_blocks):
                visible_features = self._forward_self_block(vis_block, visible_features)
                nir_features = self._forward_self_block(nir_block, nir_features)
                
        # 层归一化
        visible_features = self.visible_norm(visible_features)
        nir_features = self.nir_norm(nir_features)
        
        # 提取分类token的特征
        visible_cls = visible_features[:, 0]
        nir_cls = nir_features[:, 0]
        
        return visible_cls, nir_cls, cross_attention_weights
        
    def _forward_self_block_cross(self,
                                    block: CrossAttentionTransformerBlock,
                                    x: torch.Tensor) -> torch.Tensor:
        """
        当只有一个模态时，仅使用交叉注意力块的自注意力部分
        """
        # 只使用自注意力和MLP
        normed_x = block.norm1(x)
        self_attn_out, _ = block.self_attn(normed_x, normed_x, normed_x)
        x = x + self_attn_out
        
        normed_x = block.norm3(x)
        mlp_out = block.mlp(normed_x)
        x = x + mlp_out
        
        return x


class DynamicFusionLayer(nn.Module):
    """
    动态融合层
    根据光照条件动态调整融合权重
    """
    
    # 光照条件到融合权重的映射
    # (可见光权重, NIR权重)
    ILLUMINATION_WEIGHTS = {
        IlluminationCondition.DARK: (0.7, 0.3),
        IlluminationCondition.LOW: (0.6, 0.4),
        IlluminationCondition.NORMAL: (0.5, 0.5),
        IlluminationCondition.BRIGHT: (0.3, 0.7),
        IlluminationCondition.EXTREME: (0.1, 0.9),
        IlluminationCondition.UNKNOWN: (0.5, 0.5)
    }
    
    def __init__(self,
                 embed_dim: int = 256,
                 use_learnable_weights: bool = True):
        """
        初始化动态融合层
        
        参数:
            embed_dim: 嵌入维度
            use_learnable_weights: 是否使用可学习权重
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.use_learnable_weights = use_learnable_weights
        
        if use_learnable_weights:
            # 可学习的融合权重（基于特征）
            self.fusion_gate = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Sigmoid(),
                nn.Linear(embed_dim, 2),
                nn.Softmax(dim=-1)
            )
        else:
            self.fusion_gate = None
            
    def forward(self,
                visible_features: torch.Tensor,
                nir_features: torch.Tensor,
                illumination: IlluminationCondition = IlluminationCondition.NORMAL) -> Tuple[torch.Tensor, Tuple[float, float]]:
        """
        前向传播
        
        参数:
            visible_features: 可见光特征 (batch_size, embed_dim)
            nir_features: NIR特征 (batch_size, embed_dim)
            illumination: 光照条件
            
        返回:
            (融合特征, 融合权重)
        """
        # 处理单模态情况
        if visible_features is None:
            return nir_features, (0.0, 1.0)
            
        if nir_features is None:
            return visible_features, (1.0, 0.0)
            
        batch_size = visible_features.shape[0]
        
        # 获取基础权重
        base_vis_weight, base_nir_weight = self.ILLUMINATION_WEIGHTS.get(
            illumination, (0.5, 0.5)
        )
        
        if self.use_learnable_weights and self.fusion_gate is not None:
            # 基于特征学习权重
            concat_features = torch.cat([visible_features, nir_features], dim=-1)
            learned_weights = self.fusion_gate(concat_features)  # (batch_size, 2)
            
            # 结合基础权重和学习权重
            # 基础权重提供先验，学习权重进行微调
            alpha = 0.3  # 学习权重的影响比例
            vis_weight = (1 - alpha) * base_vis_weight + alpha * learned_weights[:, 0]
            nir_weight = (1 - alpha) * base_nir_weight + alpha * learned_weights[:, 1]
            
            # 归一化
            total = vis_weight + nir_weight
            vis_weight = vis_weight / total
            nir_weight = nir_weight / total
            
            # 融合特征
            if batch_size == 1:
                # 单样本
                fused = vis_weight * visible_features + nir_weight * nir_features
                final_weights = (float(vis_weight.item()), float(nir_weight.item()))
            else:
                # 多样本
                vis_weight = vis_weight.view(-1, 1)
                nir_weight = nir_weight.view(-1, 1)
                fused = vis_weight * visible_features + nir_weight * nir_features
                final_weights = (float(torch.mean(vis_weight).item()), float(torch.mean(nir_weight).item()))
        else:
            # 使用固定权重
            vis_weight = base_vis_weight
            nir_weight = base_nir_weight
            
            fused = vis_weight * visible_features + nir_weight * nir_features
            final_weights = (vis_weight, nir_weight)
            
        return fused, final_weights


class MultiScaleFusion(nn.Module):
    """
    多尺度融合
    融合不同层次的特征
    """
    
    def __init__(self,
                 embed_dim: int = 256,
                 num_scales: int = 3):
        """
        初始化多尺度融合
        
        参数:
            embed_dim: 嵌入维度
            num_scales: 尺度数量
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_scales = num_scales
        
        # 尺度注意力
        self.scale_attention = nn.Sequential(
            nn.Linear(embed_dim * num_scales, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_scales),
            nn.Softmax(dim=-1)
        )
        
        # 融合后的投影
        self.fusion_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
    def forward(self,
                scale_features: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        参数:
            scale_features: 各尺度特征列表 [(batch_size, embed_dim), ...]
            
        返回:
            融合特征
        """
        if len(scale_features) == 1:
            return scale_features[0]
            
        # 填充到指定尺度数
        while len(scale_features) < self.num_scales:
            scale_features.append(scale_features[-1])
            
        # 连接所有尺度特征
        concat_features = torch.cat(scale_features, dim=-1)  # (batch_size, embed_dim * num_scales)
        
        # 计算尺度注意力权重
        scale_weights = self.scale_attention(concat_features)  # (batch_size, num_scales)
        
        # 加权融合
        fused = torch.zeros_like(scale_features[0])
        for i, feat in enumerate(scale_features):
            weight = scale_weights[:, i:i+1]  # (batch_size, 1)
            fused = fused + weight * feat
            
        # 投影
        fused = self.fusion_proj(fused)
        
        return fused


class CrossAttentionFusionNetwork(nn.Module):
    """
    Cross-Attention融合网络
    完整的多光谱融合架构
    """
    
    def __init__(self,
                 # ViT参数
                 img_size: int = 64,
                 patch_size: int = 8,
                 embed_dim: int = 256,
                 depth: int = 4,
                 num_heads: int = 8,
                 
                 # 分类参数
                 num_classes: int = 4,  # UNKNOWN/OPEN/CLOSED/BLINKING
                 
                 # 其他
                 dropout: float = 0.1,
                 use_cross_attention: bool = True,
                 use_learnable_fusion: bool = True):
        """
        初始化融合网络
        
        参数:
            img_size: 图像大小
            patch_size: Patch大小
            embed_dim: 嵌入维度
            depth: Transformer层数
            num_heads: 注意力头数
            num_classes: 分类数
            dropout: Dropout率
            use_cross_attention: 是否使用交叉注意力
            use_learnable_fusion: 是否使用可学习融合
        """
        super().__init__()
        
        # 双流ViT
        self.dual_stream_vit = DualStreamViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=1,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=dropout,
            use_cross_attention=use_cross_attention
        )
        
        # 动态融合层
        self.dynamic_fusion = DynamicFusionLayer(
            embed_dim=embed_dim,
            use_learnable_weights=use_learnable_fusion
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # 睁开程度回归头
        self.openness_regressor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 眨眼检测头
        self.blink_detector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
    def forward(self,
                visible_image: torch.Tensor,
                nir_image: torch.Tensor,
                illumination: IlluminationCondition = IlluminationCondition.NORMAL) -> Tuple[torch.Tensor, Dict]:
        """
        前向传播
        
        参数:
            visible_image: 可见光图像 (batch_size, 1, img_size, img_size)
            nir_image: NIR图像 (batch_size, 1, img_size, img_size)
            illumination: 光照条件
            
        返回:
            (分类logits, 输出字典)
        """
        # 双流ViT编码
        visible_features, nir_features, cross_attn_weights = self.dual_stream_vit(
            visible_image, nir_image
        )
        
        # 动态融合
        fused_features, fusion_weights = self.dynamic_fusion(
            visible_features, nir_features, illumination
        )
        
        # 多任务输出
        logits = self.classifier(fused_features)
        openness = self.openness_regressor(fused_features).squeeze(-1)
        blink_prob = self.blink_detector(fused_features).squeeze(-1)
        
        # 构建输出字典
        outputs = {
            'logits': logits,
            'openness': openness,
            'blink_prob': blink_prob,
            'fused_features': fused_features,
            'visible_features': visible_features,
            'nir_features': nir_features,
            'fusion_weights': fusion_weights,
            'cross_attention_weights': cross_attn_weights,
            'illumination': illumination
        }
        
        return logits, outputs


class CrossAttentionFusionPredictor:
    """
    Cross-Attention融合预测器
    用于实时推理
    """
    
    STATE_MAPPING = {
        0: IlluminationCondition.UNKNOWN,  # 复用枚举
        1: IlluminationCondition.NORMAL,   # OPEN
        2: IlluminationCondition.DARK,     # CLOSED
        3: IlluminationCondition.LOW       # BLINKING
    }
    
    def __init__(self,
                 model: CrossAttentionFusionNetwork = None,
                 model_path: str = None,
                 device: str = None,
                 img_size: int = 64):
        """
        初始化预测器
        
        参数:
            model: 预训练模型
            model_path: 模型路径
            device: 计算设备
            img_size: 图像大小
        """
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.img_size = img_size
        
        # 模型
        if model is not None:
            self.model = model.to(self.device)
        else:
            # 创建默认模型
            self.model = CrossAttentionFusionNetwork(
                img_size=img_size,
                embed_dim=256,
                depth=4,
                num_heads=8,
                num_classes=4,
                use_cross_attention=True,
                use_learnable_fusion=True
            ).to(self.device)
            
        # 加载模型
        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
            
        # 评估模式
        self.model.eval()
        
        # 平滑
        self._openness_smooth = 0.7
        self._smoothed_openness = 0.5
        
        print(f"[Cross-Attention融合预测器] 初始化完成，设备: {self.device}")
        
    def _load_model(self, model_path: str):
        """
        加载模型
        """
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
                
            print(f"[Cross-Attention融合预测器] 模型已加载: {model_path}")
        except Exception as e:
            print(f"[Cross-Attention融合预测器] 模型加载失败: {e}")
            
    def preprocess(self,
                    visible_image: np.ndarray,
                    nir_image: np.ndarray) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        预处理图像
        
        参数:
            visible_image: 可见光图像
            nir_image: NIR图像
            
        返回:
            (可见光张量, NIR张量)
        """
        visible_tensor = None
        nir_tensor = None
        
        # 处理可见光
        if visible_image is not None:
            if len(visible_image.shape) == 3:
                gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = visible_image.copy()
                
            gray = cv2.resize(gray, (self.img_size, self.img_size))
            
            # 归一化
            visible_tensor = torch.from_numpy(gray).float()
            visible_tensor = visible_tensor / 255.0
            visible_tensor = (visible_tensor - 0.5) / 0.5
            visible_tensor = visible_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            visible_tensor = visible_tensor.to(self.device)
            
        # 处理NIR
        if nir_image is not None:
            if len(nir_image.shape) == 3:
                gray = cv2.cvtColor(nir_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = nir_image.copy()
                
            gray = cv2.resize(gray, (self.img_size, self.img_size))
            
            # 归一化
            nir_tensor = torch.from_numpy(gray).float()
            nir_tensor = nir_tensor / 255.0
            nir_tensor = (nir_tensor - 0.5) / 0.5
            nir_tensor = nir_tensor.unsqueeze(0).unsqueeze(0)
            nir_tensor = nir_tensor.to(self.device)
            
        return visible_tensor, nir_tensor
        
    def predict(self,
                visible_image: np.ndarray,
                nir_image: np.ndarray,
                illumination: IlluminationCondition = IlluminationCondition.NORMAL) -> FusionFeatures:
        """
        预测
        
        参数:
            visible_image: 可见光图像
            nir_image: NIR图像
            illumination: 光照条件
            
        返回:
            融合特征结果
        """
        # 预处理
        visible_tensor, nir_tensor = self.preprocess(visible_image, nir_image)
        
        with torch.no_grad():
            # 前向传播
            logits, outputs = self.model(visible_tensor, nir_tensor, illumination)
            
            # 计算概率
            probs = F.softmax(logits, dim=-1)
            
            # 平滑处理
            openness = outputs['openness'].item()
            self._smoothed_openness = (
                self._openness_smooth * self._smoothed_openness +
                (1 - self._openness_smooth) * openness
            )
            
        # 构建结果
        result = FusionFeatures(
            visible_features=outputs.get('visible_features'),
            nir_features=outputs.get('nir_features'),
            fused_features=outputs.get('fused_features'),
            fusion_weights=outputs.get('fusion_weights'),
            cross_attention_weights=outputs.get('cross_attention_weights'),
            illumination=illumination
        )
        
        return result


# 导入cv2
import cv2
import os
