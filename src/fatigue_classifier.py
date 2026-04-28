import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import os
import json


class FatigueClassifier(nn.Module):
    def __init__(self,
                 input_size: int = 64,
                 hidden_size: int = 128,
                 num_classes: int = 4,
                 dropout_rate: float = 0.3):
        """
        初始化疲劳分类器（基于神经网络）
        
        参数:
            input_size: 输入特征维度
            hidden_size: 隐藏层大小
            num_classes: 分类类别数
            dropout_rate: Dropout比率
        """
        super(FatigueClassifier, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        
        # 定义网络结构
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, num_classes),
            nn.Softmax(dim=1)
        )
        
        # 疲劳状态标签
        self.STATE_LABELS = {
            0: 'Normal',
            1: 'Low Fatigue',
            2: 'Medium Fatigue',
            3: 'High Fatigue'
        }
        
        self.STATE_SCORES = {
            0: 0,
            1: 1,
            2: 2,
            3: 3
        }
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量
            
        返回:
            输出概率张量
        """
        return self.model(x)
    
    def predict(self, 
                features: np.ndarray,
                device: str = 'cpu') -> Tuple[int, float, np.ndarray]:
        """
        预测疲劳状态
        
        参数:
            features: 特征向量 numpy array
            device: 计算设备 ('cpu' 或 'cuda')
            
        返回:
            (预测类别索引, 最大概率, 所有类别概率)
        """
        self.eval()
        
        # 转换为tensor
        x = torch.FloatTensor(features).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = self.forward(x)
            probabilities = outputs[0].cpu().numpy()
            
        predicted_class = np.argmax(probabilities)
        max_prob = probabilities[predicted_class]
        
        return int(predicted_class), float(max_prob), probabilities
    
    def get_state_label(self, class_idx: int) -> str:
        """
        获取状态标签
        
        参数:
            class_idx: 类别索引
            
        返回:
            状态标签字符串
        """
        return self.STATE_LABELS.get(class_idx, 'Unknown')
    
    def get_state_score(self, class_idx: int) -> int:
        """
        获取状态评分
        
        参数:
            class_idx: 类别索引
            
        返回:
            状态评分
        """
        return self.STATE_SCORES.get(class_idx, 0)
    
    def save_model(self, path: str):
        """
        保存模型
        
        参数:
            path: 保存路径
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_classes': self.num_classes
        }, path)
        
    def load_model(self, path: str, device: str = 'cpu'):
        """
        加载模型
        
        参数:
            path: 模型路径
            device: 计算设备
        """
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=device)
            self.load_state_dict(checkpoint['model_state_dict'])
            self.to(device)
            print(f"Model loaded from {path}")
        else:
            print(f"Model file not found: {path}")


class RuleBasedFatigueClassifier:
    def __init__(self,
                 perclos_threshold: float = 30.0,
                 yawn_frequency_threshold: float = 3.0,
                 head_pose_threshold: float = 25.0):
        """
        初始化基于规则的疲劳分类器
        
        参数:
            perclos_threshold: PERCLOS阈值（%）
            yawn_frequency_threshold: 哈欠频率阈值（次/分钟）
            head_pose_threshold: 头部姿态阈值（度）
        """
        self.perclos_threshold = perclos_threshold
        self.yawn_frequency_threshold = yawn_frequency_threshold
        self.head_pose_threshold = head_pose_threshold
        
        # 疲劳状态标签
        self.STATE_LABELS = {
            0: 'Normal',
            1: 'Low Fatigue',
            2: 'Medium Fatigue',
            3: 'High Fatigue'
        }
        
        # 权重配置
        self.WEIGHTS = {
            'perclos': 0.4,
            'yawn_frequency': 0.3,
            'head_pose': 0.2,
            'eye_closed': 0.1
        }
        
    def classify(self,
                 perclos: float,
                 yawn_frequency: float,
                 head_pose: Optional[Dict[str, float]],
                 is_eye_closed: bool,
                 is_yawning: bool,
                 is_abnormal_pose: bool) -> Tuple[int, float, Dict[str, float]]:
        """
        基于规则进行疲劳分类
        
        参数:
            perclos: PERCLOS值
            yawn_frequency: 哈欠频率
            head_pose: 头部姿态角度
            is_eye_closed: 是否连续闭眼
            is_yawning: 是否正在打哈欠
            is_abnormal_pose: 是否为异常姿态
            
        返回:
            (疲劳类别索引, 综合评分, 各因子得分)
        """
        # 计算各因子的得分（0-1之间）
        scores = {}
        
        # PERCLOS得分
        perclos_normalized = min(perclos / self.perclos_threshold, 1.0)
        scores['perclos'] = perclos_normalized
        
        # 哈欠频率得分
        yawn_normalized = min(yawn_frequency / self.yawn_frequency_threshold, 1.0)
        scores['yawn_frequency'] = yawn_normalized
        
        # 头部姿态得分
        if head_pose is not None:
            yaw = abs(head_pose.get('yaw', 0.0))
            pitch = abs(head_pose.get('pitch', 0.0))
            max_pose = max(yaw, pitch)
            pose_normalized = min(max_pose / self.head_pose_threshold, 1.0)
            scores['head_pose'] = pose_normalized
        else:
            scores['head_pose'] = 0.0
            
        # 瞬时状态得分
        eye_closed_score = 1.0 if is_eye_closed else 0.0
        scores['eye_closed'] = eye_closed_score
        
        # 计算加权综合得分
        total_score = 0.0
        for factor, weight in self.WEIGHTS.items():
            total_score += scores.get(factor, 0.0) * weight
            
        # 根据综合得分确定疲劳类别
        if total_score < 0.2:
            fatigue_class = 0  # Normal
        elif total_score < 0.4:
            fatigue_class = 1  # Low Fatigue
        elif total_score < 0.7:
            fatigue_class = 2  # Medium Fatigue
        else:
            fatigue_class = 3  # High Fatigue
            
        # 特殊情况：多个严重指标同时出现
        severe_count = 0
        if perclos >= self.perclos_threshold:
            severe_count += 1
        if yawn_frequency >= self.yawn_frequency_threshold:
            severe_count += 1
        if is_eye_closed:
            severe_count += 1
        if is_abnormal_pose:
            severe_count += 1
            
        if severe_count >= 3:
            fatigue_class = 3  # 强制升级为高疲劳
            
        return fatigue_class, total_score, scores
    
    def get_state_label(self, class_idx: int) -> str:
        """
        获取状态标签
        
        参数:
            class_idx: 类别索引
            
        返回:
            状态标签字符串
        """
        return self.STATE_LABELS.get(class_idx, 'Unknown')
    
    def get_alarm_level(self, class_idx: int) -> int:
        """
        根据疲劳类别获取报警级别
        
        参数:
            class_idx: 类别索引
            
        返回:
            报警级别 (0-3)
        """
        # Normal (0) -> 无报警
        # Low (1) -> 一级报警
        # Medium (2) -> 二级报警
        # High (3) -> 三级报警
        return class_idx


class FatigueScoreCalculator:
    def __init__(self,
                 smoothing_window: int = 30):
        """
        初始化疲劳评分计算器
        
        参数:
            smoothing_window: 平滑窗口大小（帧数）
        """
        self.smoothing_window = smoothing_window
        self.score_history = []
        
        # 疲劳状态标签和颜色
        self.STATE_INFO = {
            0: {'label': 'Normal', 'color': (0, 255, 0)},
            1: {'label': 'Low Fatigue', 'color': (0, 255, 255)},
            2: {'label': 'Medium Fatigue', 'color': (0, 165, 255)},
            3: {'label': 'High Fatigue', 'color': (0, 0, 255)}
        }
        
    def update_score(self, 
                     class_idx: int, 
                     raw_score: float) -> Tuple[int, float]:
        """
        更新疲劳评分（带平滑）
        
        参数:
            class_idx: 原始类别索引
            raw_score: 原始综合评分
            
        返回:
            (平滑后的类别索引, 平滑后的评分)
        """
        # 添加到历史
        self.score_history.append(raw_score)
        
        # 限制历史长度
        if len(self.score_history) > self.smoothing_window:
            self.score_history.pop(0)
            
        # 计算平滑后的评分
        smoothed_score = np.mean(self.score_history)
        
        # 根据平滑评分确定类别
        if smoothed_score < 0.2:
            smoothed_class = 0
        elif smoothed_score < 0.4:
            smoothed_class = 1
        elif smoothed_score < 0.7:
            smoothed_class = 2
        else:
            smoothed_class = 3
            
        return smoothed_class, float(smoothed_score)
    
    def get_state_info(self, class_idx: int) -> Dict:
        """
        获取状态信息
        
        参数:
            class_idx: 类别索引
            
        返回:
            包含标签和颜色的字典
        """
        return self.STATE_INFO.get(class_idx, 
                                   {'label': 'Unknown', 'color': (255, 255, 255)})
    
    def reset(self):
        """
        重置状态
        """
        self.score_history = []
