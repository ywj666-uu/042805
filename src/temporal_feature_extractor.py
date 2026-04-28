import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import deque
import time
import torch


class TemporalFeatureExtractor:
    """
    时序特征提取器
    专门为LSTM/GRU等时序模型设计
    """
    
    def __init__(self,
                 sequence_length: int = 60,
                 feature_dim: int = 16,
                 overlap: float = 0.5,
                 normalize: bool = True):
        """
        初始化时序特征提取器
        
        参数:
            sequence_length: 序列长度（帧数）
            feature_dim: 每帧特征维度
            overlap: 序列重叠比例 (0-1)
            normalize: 是否归一化特征
        """
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.overlap = overlap
        self.normalize = normalize
        
        # 计算步长
        self.step_size = max(1, int(sequence_length * (1 - overlap)))
        
        # 特征缓冲区
        self.feature_buffer = deque(maxlen=sequence_length * 3)  # 3倍长度用于滑动窗口
        
        # 归一化统计量
        self.feature_means = None
        self.feature_stds = None
        
        # 特征名称
        self.FEATURE_NAMES = [
            'ear',                    # 0: 眼睛纵横比
            'perclos',                # 1: PERCLOS值
            'mouth_ratio',            # 2: 嘴巴张开比例
            'yawn_frequency',         # 3: 哈欠频率
            'head_yaw',               # 4: 头部偏航角
            'head_pitch',             # 5: 头部俯仰角
            'head_roll',              # 6: 头部翻滚角
            'is_eye_closed',          # 7: 是否闭眼（布尔）
            'is_yawning',             # 8: 是否打哈欠（布尔）
            'is_abnormal_pose',       # 9: 是否异常姿态（布尔）
            'ear_change_rate',        # 10: EAR变化率
            'perclos_change_rate',    # 11: PERCLOS变化率
            'mouth_change_rate',      # 12: 嘴巴比例变化率
            'head_yaw_abs',           # 13: 绝对偏航角
            'head_pitch_abs',         # 14: 绝对俯仰角
            'blink_intensity'         # 15: 眨眼强度
        ]
        
        assert len(self.FEATURE_NAMES) >= feature_dim, \
            f"feature_dim={feature_dim} 超过最大可用特征数 {len(self.FEATURE_NAMES)}"
            
    def extract_frame_features(self,
                                ear: float,
                                perclos: float,
                                mouth_ratio: float,
                                yawn_frequency: float,
                                head_pose: Optional[Dict[str, float]],
                                is_eye_closed: bool,
                                is_yawning: bool,
                                is_abnormal_pose: bool,
                                prev_features: Optional[np.ndarray] = None) -> np.ndarray:
        """
        提取单帧特征
        
        参数:
            各项检测指标
            prev_features: 上一帧特征（用于计算变化率）
            
        返回:
            单帧特征向量
        """
        features = []
        
        # 1. 基础特征
        features.append(float(ear))
        features.append(float(perclos))
        features.append(float(mouth_ratio))
        features.append(float(yawn_frequency))
        
        # 2. 头部姿态
        if head_pose is not None:
            features.append(float(head_pose.get('yaw', 0.0)))
            features.append(float(head_pose.get('pitch', 0.0)))
            features.append(float(head_pose.get('roll', 0.0)))
        else:
            features.extend([0.0, 0.0, 0.0])
            
        # 3. 状态特征（布尔转浮点）
        features.append(1.0 if is_eye_closed else 0.0)
        features.append(1.0 if is_yawning else 0.0)
        features.append(1.0 if is_abnormal_pose else 0.0)
        
        # 4. 变化率特征（基于上一帧）
        if prev_features is not None and len(prev_features) >= 4:
            ear_change = (ear - prev_features[0]) / max(abs(prev_features[0]), 0.01)
            perclos_change = (perclos - prev_features[1]) / max(prev_features[1], 0.01)
            mouth_change = (mouth_ratio - prev_features[2]) / max(prev_features[2], 0.01)
        else:
            ear_change = 0.0
            perclos_change = 0.0
            mouth_change = 0.0
            
        features.append(float(np.clip(ear_change, -1.0, 1.0)))
        features.append(float(np.clip(perclos_change, -1.0, 1.0)))
        features.append(float(np.clip(mouth_change, -1.0, 1.0)))
        
        # 5. 派生特征
        if head_pose is not None:
            features.append(float(abs(head_pose.get('yaw', 0.0))))
            features.append(float(abs(head_pose.get('pitch', 0.0))))
        else:
            features.extend([0.0, 0.0])
            
        # 6. 眨眼强度（基于EAR的变化）
        blink_intensity = 1.0 - ear if ear < 0.3 else 0.0
        features.append(float(blink_intensity))
        
        # 截断或填充到指定维度
        feature_array = np.array(features[:self.feature_dim], dtype=np.float32)
        
        if len(feature_array) < self.feature_dim:
            feature_array = np.pad(
                feature_array,
                (0, self.feature_dim - len(feature_array)),
                mode='constant'
            )
            
        return feature_array
    
    def add_frame_features(self, features: np.ndarray):
        """
        添加一帧特征到缓冲区
        
        参数:
            features: 单帧特征向量
        """
        self.feature_buffer.append(features.copy())
        
    def is_sequence_ready(self) -> bool:
        """
        检查是否有足够的数据形成一个完整序列
        
        返回:
            是否准备好
        """
        return len(self.feature_buffer) >= self.sequence_length
    
    def get_sequences(self) -> List[np.ndarray]:
        """
        获取当前可用的所有序列（滑动窗口）
        
        返回:
            序列列表，每个序列形状为 (sequence_length, feature_dim)
        """
        if not self.is_sequence_ready():
            return []
            
        sequences = []
        buffer_list = list(self.feature_buffer)
        buffer_len = len(buffer_list)
        
        # 使用滑动窗口生成序列
        start_idx = 0
        while start_idx + self.sequence_length <= buffer_len:
            sequence = np.array(
                buffer_list[start_idx:start_idx + self.sequence_length],
                dtype=np.float32
            )
            
            # 归一化（如果需要）
            if self.normalize:
                sequence = self._normalize_sequence(sequence)
                
            sequences.append(sequence)
            start_idx += self.step_size
            
        return sequences
    
    def get_latest_sequence(self) -> Optional[np.ndarray]:
        """
        获取最新的完整序列
        
        返回:
            最新序列或None
        """
        if not self.is_sequence_ready():
            return None
            
        buffer_list = list(self.feature_buffer)
        sequence = np.array(
            buffer_list[-self.sequence_length:],
            dtype=np.float32
        )
        
        if self.normalize:
            sequence = self._normalize_sequence(sequence)
            
        return sequence
    
    def _normalize_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        归一化序列
        
        参数:
            sequence: 输入序列 (sequence_length, feature_dim)
            
        返回:
            归一化后的序列
        """
        # 如果有预计算的统计量，使用它们
        if self.feature_means is not None and self.feature_stds is not None:
            normalized = (sequence - self.feature_means) / (self.feature_stds + 1e-8)
            return np.clip(normalized, -5.0, 5.0)
            
        # 否则使用序列内归一化（每个特征独立）
        normalized = sequence.copy()
        
        for i in range(sequence.shape[1]):
            feature_col = sequence[:, i]
            mean = np.mean(feature_col)
            std = np.std(feature_col) + 1e-8
            
            normalized[:, i] = (feature_col - mean) / std
            normalized[:, i] = np.clip(normalized[:, i], -5.0, 5.0)
            
        return normalized
    
    def set_normalization_stats(self, means: np.ndarray, stds: np.ndarray):
        """
        设置归一化统计量（用于推理时使用训练集的统计量）
        
        参数:
            means: 特征均值
            stds: 特征标准差
        """
        self.feature_means = means.astype(np.float32)
        self.feature_stds = stds.astype(np.float32)
        
    def compute_normalization_stats(self, sequences: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        从序列列表计算归一化统计量
        
        参数:
            sequences: 序列列表
            
        返回:
            (均值, 标准差)
        """
        if not sequences:
            return np.zeros(self.feature_dim, dtype=np.float32), \
                   np.ones(self.feature_dim, dtype=np.float32)
                   
        # 合并所有序列
        all_features = np.concatenate(sequences, axis=0)
        
        means = np.mean(all_features, axis=0)
        stds = np.std(all_features, axis=0) + 1e-8
        
        return means.astype(np.float32), stds.astype(np.float32)
    
    def get_buffer_state(self) -> Dict:
        """
        获取缓冲区状态
        
        返回:
            状态信息字典
        """
        return {
            'buffer_size': len(self.feature_buffer),
            'sequence_length': self.sequence_length,
            'step_size': self.step_size,
            'feature_dim': self.feature_dim,
            'is_ready': self.is_sequence_ready(),
            'available_sequences': max(0, (len(self.feature_buffer) - self.sequence_length) // self.step_size + 1) if self.is_sequence_ready() else 0
        }
    
    def reset(self):
        """
        重置状态
        """
        self.feature_buffer.clear()
        
    def to_tensor(self, sequence: np.ndarray, device: str = 'cpu') -> torch.Tensor:
        """
        将numpy序列转换为PyTorch张量
        
        参数:
            sequence: numpy序列
            device: 计算设备
            
        返回:
            PyTorch张量 (batch_size=1, sequence_length, feature_dim)
        """
        tensor = torch.from_numpy(sequence).float().to(device)
        return tensor.unsqueeze(0)  # 添加batch维度


class SequenceDataset:
    """
    序列数据集（用于训练LSTM模型）
    """
    
    def __init__(self,
                 sequences: List[np.ndarray],
                 labels: List[int],
                 transform: bool = True):
        """
        初始化数据集
        
        参数:
            sequences: 序列列表，每个形状为 (sequence_length, feature_dim)
            labels: 标签列表
            transform: 是否应用变换
        """
        self.sequences = sequences
        self.labels = labels
        self.transform = transform
        
        assert len(sequences) == len(labels), \
            f"序列数量 ({len(sequences)}) 与标签数量 ({len(labels)}) 不匹配"
            
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]
        
        # 转换为张量
        sequence_tensor = torch.from_numpy(sequence).float()
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return sequence_tensor, label_tensor


class FeatureStatistics:
    """
    特征统计量计算和保存
    """
    
    def __init__(self, feature_dim: int = 16):
        """
        初始化
        
        参数:
            feature_dim: 特征维度
        """
        self.feature_dim = feature_dim
        
        # 累积统计量
        self.n_samples = 0
        self.sum_features = np.zeros(feature_dim, dtype=np.float64)
        self.sum_squared = np.zeros(feature_dim, dtype=np.float64)
        
        # 极值
        self.min_features = np.full(feature_dim, np.inf, dtype=np.float64)
        self.max_features = np.full(feature_dim, -np.inf, dtype=np.float64)
        
    def update(self, features: np.ndarray):
        """
        更新统计量
        
        参数:
            features: 特征向量 (feature_dim,) 或 (n, feature_dim)
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
            
        n = features.shape[0]
        
        self.n_samples += n
        self.sum_features += np.sum(features, axis=0)
        self.sum_squared += np.sum(features ** 2, axis=0)
        
        self.min_features = np.minimum(self.min_features, np.min(features, axis=0))
        self.max_features = np.maximum(self.max_features, np.max(features, axis=0))
        
    def get_stats(self) -> Dict:
        """
        获取统计量
        
        返回:
            包含均值、标准差、最小值、最大值的字典
        """
        if self.n_samples == 0:
            return {
                'mean': np.zeros(self.feature_dim, dtype=np.float32),
                'std': np.ones(self.feature_dim, dtype=np.float32),
                'min': np.zeros(self.feature_dim, dtype=np.float32),
                'max': np.ones(self.feature_dim, dtype=np.float32),
                'n_samples': 0
            }
            
        mean = self.sum_features / self.n_samples
        var = (self.sum_squared / self.n_samples) - (mean ** 2)
        std = np.sqrt(np.maximum(var, 1e-8))
        
        return {
            'mean': mean.astype(np.float32),
            'std': std.astype(np.float32),
            'min': self.min_features.astype(np.float32),
            'max': self.max_features.astype(np.float32),
            'n_samples': self.n_samples
        }
        
    def save(self, path: str):
        """
        保存统计量到文件
        
        参数:
            path: 文件路径
        """
        stats = self.get_stats()
        np.savez(
            path,
            mean=stats['mean'],
            std=stats['std'],
            min=stats['min'],
            max=stats['max'],
            n_samples=np.array([stats['n_samples']])
        )
        
    def load(self, path: str):
        """
        从文件加载统计量
        
        参数:
            path: 文件路径
        """
        data = np.load(path)
        
        self.sum_features = data['mean'] * data['n_samples'][0]
        # 注意：无法精确恢复sum_squared，但可以近似
        var = data['std'] ** 2
        mean = data['mean']
        n = data['n_samples'][0]
        
        self.sum_squared = n * (var + mean ** 2)
        self.min_features = data['min']
        self.max_features = data['max']
        self.n_samples = n


def extract_label_from_rules(ear: float,
                             perclos: float,
                             yawn_frequency: float,
                             head_pose: Optional[Dict[str, float]],
                             is_eye_closed: bool,
                             is_yawning: bool,
                             is_abnormal_pose: bool) -> int:
    """
    基于规则生成伪标签（用于无监督或半监督学习）
    
    参数:
        各项检测指标
        
    返回:
        标签 (0-3)
    """
    score = 0.0
    
    # PERCLOS贡献
    if perclos > 40:
        score += 3.0
    elif perclos > 30:
        score += 2.0
    elif perclos > 15:
        score += 1.0
        
    # 哈欠频率贡献
    if yawn_frequency > 5:
        score += 2.5
    elif yawn_frequency > 3:
        score += 1.5
    elif yawn_frequency > 1:
        score += 0.5
        
    # 连续闭眼贡献
    if is_eye_closed:
        score += 2.0
        
    # 正在打哈欠
    if is_yawning:
        score += 1.0
        
    # 异常头部姿态
    if is_abnormal_pose:
        score += 1.5
        
    # 头部姿态角度
    if head_pose is not None:
        yaw_abs = abs(head_pose.get('yaw', 0.0))
        pitch_abs = abs(head_pose.get('pitch', 0.0))
        
        if yaw_abs > 30 or pitch_abs > 25:
            score += 1.0
            
    # 确定标签
    if score < 2.0:
        return 0  # Normal
    elif score < 4.0:
        return 1  # Low
    elif score < 6.0:
        return 2  # Medium
    else:
        return 3  # High
