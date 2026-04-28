import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from collections import deque
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import json
import csv
from abc import ABC, abstractmethod


class BaseDatasetLoader(ABC):
    """
    数据集加载器基类
    """
    
    def __init__(self,
                 data_dir: str,
                 sequence_length: int = 60,
                 feature_dim: int = 16,
                 step_size: int = 30):
        """
        初始化
        
        参数:
            data_dir: 数据目录
            sequence_length: 序列长度
            feature_dim: 特征维度
            step_size: 滑动窗口步长
        """
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.step_size = step_size
        
        # 数据集统计
        self.sequences = []
        self.labels = []
        self.metadata = {}
        
    @abstractmethod
    def load(self) -> Tuple[List[np.ndarray], List[int]]:
        """
        加载数据集
        
        返回:
            (序列列表, 标签列表)
        """
        pass
    
    @abstractmethod
    def get_metadata(self) -> Dict:
        """
        获取数据集元数据
        
        返回:
            元数据字典
        """
        pass


class NTHUDDDLoader(BaseDatasetLoader):
    """
    NTHU-DDD数据集加载器
    
    NTHU-DDD数据集结构（典型）:
    data_dir/
    ├── subject01/
    │   ├── sleepy/
    │   │   ├── video1.mp4
    │   │   └── ...
    │   └── normal/
    │       ├── video1.mp4
    │       └── ...
    ├── subject02/
    │   └── ...
    └── annotations.csv (可选)
    
    或者特征文件格式：
    data_dir/
    ├── features/
    │   ├── subject01_sleepy_001.npy
    │   └── ...
    └── labels.csv
    """
    
    # 标签映射
    LABEL_MAPPING = {
        'normal': 0,
        'alert': 0,
        'awake': 0,
        'sleepy': 3,
        'drowsy': 2,
        'tired': 2,
        'yawning': 1,
        'low_fatigue': 1,
        'medium_fatigue': 2,
        'high_fatigue': 3
    }
    
    def __init__(self,
                 data_dir: str,
                 sequence_length: int = 60,
                 feature_dim: int = 16,
                 step_size: int = 30,
                 use_precomputed_features: bool = True,
                 feature_extractor: Optional[Callable] = None):
        """
        初始化NTHU-DDD加载器
        
        参数:
            use_precomputed_features: 是否使用预计算的特征文件
            feature_extractor: 特征提取函数（如果不使用预计算特征）
        """
        super().__init__(data_dir, sequence_length, feature_dim, step_size)
        
        self.use_precomputed_features = use_precomputed_features
        self.feature_extractor = feature_extractor
        
        # 视频捕获缓存
        self._video_captures = {}
        
    def load(self) -> Tuple[List[np.ndarray], List[int]]:
        """
        加载NTHU-DDD数据集
        """
        print(f"正在加载NTHU-DDD数据集: {self.data_dir}")
        
        self.sequences = []
        self.labels = []
        
        # 检查是否有预计算的特征
        features_dir = os.path.join(self.data_dir, 'features')
        labels_file = os.path.join(self.data_dir, 'labels.csv')
        
        if self.use_precomputed_features and os.path.exists(features_dir):
            print("发现预计算特征目录，正在加载...")
            self._load_from_features(features_dir, labels_file)
        else:
            print("从视频文件加载...")
            self._load_from_videos()
            
        # 更新元数据
        self.metadata = {
            'total_sequences': len(self.sequences),
            'sequence_length': self.sequence_length,
            'feature_dim': self.feature_dim,
            'label_distribution': self._get_label_distribution()
        }
        
        print(f"加载完成: {len(self.sequences)} 个序列")
        print(f"标签分布: {self.metadata['label_distribution']}")
        
        return self.sequences, self.labels
    
    def _load_from_features(self, features_dir: str, labels_file: str):
        """
        从预计算的特征文件加载
        """
        # 读取标签文件
        label_map = {}
        if os.path.exists(labels_file):
            with open(labels_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    filename = row.get('filename', row.get('file', ''))
                    label_str = row.get('label', row.get('fatigue_level', 'normal'))
                    label = self._parse_label(label_str)
                    label_map[filename] = label
                    
        # 加载特征文件
        feature_files = [f for f in os.listdir(features_dir) if f.endswith('.npy')]
        
        for feat_file in feature_files:
            feat_path = os.path.join(features_dir, feat_file)
            
            try:
                # 加载特征 (shape: [n_frames, feature_dim] 或 [sequence_length, feature_dim])
                features = np.load(feat_path)
                
                # 确定标签
                if feat_file in label_map:
                    label = label_map[feat_file]
                else:
                    # 从文件名推断标签
                    label = self._infer_label_from_filename(feat_file)
                    
                # 处理序列
                if features.ndim == 2:
                    if features.shape[0] == self.sequence_length:
                        # 已经是单个序列
                        self.sequences.append(features.astype(np.float32))
                        self.labels.append(label)
                    elif features.shape[0] > self.sequence_length:
                        # 需要滑动窗口
                        sequences = self._extract_sequences(features)
                        self.sequences.extend(sequences)
                        self.labels.extend([label] * len(sequences))
                        
            except Exception as e:
                print(f"警告: 无法加载文件 {feat_file}: {e}")
                
    def _load_from_videos(self):
        """
        从视频文件加载并提取特征
        """
        if self.feature_extractor is None:
            raise RuntimeError("需要提供feature_extractor来从视频提取特征")
            
        # 遍历目录寻找视频
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    video_path = os.path.join(root, file)
                    
                    # 从路径推断标签
                    label = self._infer_label_from_path(video_path)
                    
                    print(f"处理视频: {video_path}, 标签: {label}")
                    
                    # 提取特征序列
                    sequences = self._process_video(video_path, label)
                    
                    self.sequences.extend(sequences)
                    self.labels.extend([label] * len(sequences))
                    
    def _process_video(self, video_path: str, label: int) -> List[np.ndarray]:
        """
        处理单个视频，提取特征序列
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"警告: 无法打开视频 {video_path}")
            return []
            
        # 特征缓冲区
        feature_buffer = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 使用提供的特征提取器
            features = self.feature_extractor(frame)
            
            if features is not None:
                feature_buffer.append(features)
                
        cap.release()
        
        # 提取序列
        if len(feature_buffer) >= self.sequence_length:
            feature_array = np.array(feature_buffer, dtype=np.float32)
            return self._extract_sequences(feature_array)
        else:
            return []
            
    def _extract_sequences(self, features: np.ndarray) -> List[np.ndarray]:
        """
        从特征数组中使用滑动窗口提取序列
        """
        sequences = []
        n_frames = features.shape[0]
        
        start_idx = 0
        while start_idx + self.sequence_length <= n_frames:
            sequence = features[start_idx:start_idx + self.sequence_length].copy()
            sequences.append(sequence.astype(np.float32))
            start_idx += self.step_size
            
        return sequences
    
    def _parse_label(self, label_str: str) -> int:
        """
        解析标签字符串
        """
        label_str = label_str.lower().strip()
        
        # 尝试直接映射
        if label_str in self.LABEL_MAPPING:
            return self.LABEL_MAPPING[label_str]
            
        # 尝试数字转换
        try:
            label_int = int(label_str)
            if 0 <= label_int <= 3:
                return label_int
        except ValueError:
            pass
            
        # 模糊匹配
        for key, value in self.LABEL_MAPPING.items():
            if key in label_str:
                return value
                
        # 默认返回正常
        return 0
    
    def _infer_label_from_filename(self, filename: str) -> int:
        """
        从文件名推断标签
        """
        filename_lower = filename.lower()
        
        for key, value in self.LABEL_MAPPING.items():
            if key in filename_lower:
                return value
                
        return 0
    
    def _infer_label_from_path(self, path: str) -> int:
        """
        从路径推断标签
        """
        path_lower = path.lower()
        
        for key, value in self.LABEL_MAPPING.items():
            if f'/{key}/' in path_lower or f'\\{key}\\' in path_lower:
                return value
            if key in path_lower:
                return value
                
        return 0
    
    def _get_label_distribution(self) -> Dict[int, int]:
        """
        获取标签分布
        """
        distribution = {}
        for label in self.labels:
            distribution[label] = distribution.get(label, 0) + 1
        return dict(sorted(distribution.items()))
    
    def get_metadata(self) -> Dict:
        """
        获取元数据
        """
        return self.metadata
    
    def __del__(self):
        """
        清理
        """
        for cap in self._video_captures.values():
            cap.release()


class CustomDataset(Dataset):
    """
    自定义PyTorch数据集
    """
    
    def __init__(self,
                 sequences: List[np.ndarray],
                 labels: List[int],
                 transform: Optional[Callable] = None,
                 normalize: bool = True,
                 mean: Optional[np.ndarray] = None,
                 std: Optional[np.ndarray] = None):
        """
        初始化数据集
        
        参数:
            sequences: 序列列表
            labels: 标签列表
            transform: 变换函数
            normalize: 是否归一化
            mean: 均值（用于归一化）
            std: 标准差（用于归一化）
        """
        self.sequences = sequences
        self.labels = labels
        self.transform = transform
        self.normalize = normalize
        
        # 计算统计量（如果需要）
        if normalize and (mean is None or std is None):
            all_features = np.concatenate(sequences, axis=0)
            self.mean = np.mean(all_features, axis=0).astype(np.float32)
            self.std = np.std(all_features, axis=0).astype(np.float32) + 1e-8
        else:
            self.mean = mean.astype(np.float32) if mean is not None else None
            self.std = std.astype(np.float32) if std is not None else None
            
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]
        
        # 归一化
        if self.normalize and self.mean is not None and self.std is not None:
            sequence = (sequence - self.mean) / self.std
            sequence = np.clip(sequence, -5.0, 5.0)
            
        # 应用变换
        if self.transform is not None:
            sequence = self.transform(sequence)
            
        # 转换为张量
        sequence_tensor = torch.from_numpy(sequence).float()
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return sequence_tensor, label_tensor
    
    def get_normalization_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取归一化统计量
        
        返回:
            (均值, 标准差)
        """
        return self.mean, self.std


class DataAugmentation:
    """
    时序数据增强
    """
    
    @staticmethod
    def time_warp(sequence: np.ndarray, 
                  warp_factor: float = 0.2) -> np.ndarray:
        """
        时间扭曲
        
        参数:
            sequence: 输入序列 (sequence_length, feature_dim)
            warp_factor: 扭曲因子
            
        返回:
            增强后的序列
        """
        seq_len, feat_dim = sequence.shape
        
        # 随机扭曲因子
        warp = np.random.uniform(1 - warp_factor, 1 + warp_factor)
        
        # 新的时间索引
        original_indices = np.arange(seq_len)
        warped_indices = np.clip(
            original_indices * warp,
            0, seq_len - 1
        ).astype(int)
        
        # 采样
        augmented = sequence[warped_indices]
        
        return augmented
    
    @staticmethod
    def add_noise(sequence: np.ndarray,
                  noise_std: float = 0.05) -> np.ndarray:
        """
        添加高斯噪声
        
        参数:
            sequence: 输入序列
            noise_std: 噪声标准差
            
        返回:
            增强后的序列
        """
        noise = np.random.normal(0, noise_std, sequence.shape).astype(np.float32)
        return sequence + noise
    
    @staticmethod
    def feature_dropout(sequence: np.ndarray,
                        dropout_rate: float = 0.1) -> np.ndarray:
        """
        随机特征 dropout
        
        参数:
            sequence: 输入序列
            dropout_rate: dropout比例
            
        返回:
            增强后的序列
        """
        mask = np.random.binomial(1, 1 - dropout_rate, sequence.shape).astype(np.float32)
        # 保持均值不变
        return sequence * mask / (1 - dropout_rate + 1e-8)
    
    @staticmethod
    def time_mask(sequence: np.ndarray,
                  mask_ratio: float = 0.1) -> np.ndarray:
        """
        时间掩码（将部分时间步设为0）
        
        参数:
            sequence: 输入序列
            mask_ratio: 掩码比例
            
        返回:
            增强后的序列
        """
        seq_len = sequence.shape[0]
        mask_length = int(seq_len * mask_ratio)
        
        if mask_length > 0:
            start_idx = np.random.randint(0, seq_len - mask_length + 1)
            augmented = sequence.copy()
            augmented[start_idx:start_idx + mask_length] = 0
            return augmented
            
        return sequence.copy()
    
    @staticmethod
    def random_apply(sequence: np.ndarray,
                     augmentation_funcs: List[Callable],
                     apply_prob: float = 0.5) -> np.ndarray:
        """
        随机应用增强
        
        参数:
            sequence: 输入序列
            augmentation_funcs: 增强函数列表
            apply_prob: 应用概率
            
        返回:
            增强后的序列
        """
        augmented = sequence.copy()
        
        for func in augmentation_funcs:
            if np.random.random() < apply_prob:
                augmented = func(augmented)
                
        return augmented


def split_dataset(sequences: List[np.ndarray],
                  labels: List[int],
                  train_ratio: float = 0.7,
                  val_ratio: float = 0.15,
                  test_ratio: float = 0.15,
                  random_seed: int = 42,
                  stratified: bool = True) -> Dict[str, Tuple[List, List]]:
    """
    划分数据集
    
    参数:
        sequences: 序列列表
        labels: 标签列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子
        stratified: 是否分层抽样
        
    返回:
        包含 'train', 'val', 'test' 的字典
    """
    np.random.seed(random_seed)
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "比例之和必须为1"
        
    if stratified:
        # 分层抽样
        from collections import defaultdict
        
        # 按标签分组
        label_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            label_to_indices[label].append(idx)
            
        train_seq, train_lbl = [], []
        val_seq, val_lbl = [], []
        test_seq, test_lbl = [], []
        
        for label, indices in label_to_indices.items():
            n = len(indices)
            shuffled = np.random.permutation(indices)
            
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))
            
            # 训练集
            for idx in shuffled[:train_end]:
                train_seq.append(sequences[idx])
                train_lbl.append(labels[idx])
                
            # 验证集
            for idx in shuffled[train_end:val_end]:
                val_seq.append(sequences[idx])
                val_lbl.append(labels[idx])
                
            # 测试集
            for idx in shuffled[val_end:]:
                test_seq.append(sequences[idx])
                test_lbl.append(labels[idx])
    else:
        # 简单随机划分
        n = len(sequences)
        indices = np.random.permutation(n)
        
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]
        
        train_seq = [sequences[i] for i in train_idx]
        train_lbl = [labels[i] for i in train_idx]
        
        val_seq = [sequences[i] for i in val_idx]
        val_lbl = [labels[i] for i in val_idx]
        
        test_seq = [sequences[i] for i in test_idx]
        test_lbl = [labels[i] for i in test_idx]
        
    print(f"数据集划分:")
    print(f"  训练集: {len(train_seq)} 序列")
    print(f"  验证集: {len(val_seq)} 序列")
    print(f"  测试集: {len(test_seq)} 序列")
    
    return {
        'train': (train_seq, train_lbl),
        'val': (val_seq, val_lbl),
        'test': (test_seq, test_lbl)
    }


def create_dataloaders(split_data: Dict[str, Tuple[List, List]],
                       batch_size: int = 32,
                       normalize: bool = True,
                       use_augmentation: bool = True,
                       num_workers: int = 0) -> Dict[str, DataLoader]:
    """
    创建DataLoader
    
    参数:
        split_data: 划分后的数据
        batch_size: 批次大小
        normalize: 是否归一化
        use_augmentation: 是否使用数据增强
        num_workers: 工作进程数
        
    返回:
        包含 'train', 'val', 'test' DataLoader 的字典
    """
    train_seq, train_lbl = split_data['train']
    val_seq, val_lbl = split_data['val']
    test_seq, test_lbl = split_data['test']
    
    # 训练集变换（包含增强）
    train_transform = None
    if use_augmentation:
        def aug_transform(seq):
            return DataAugmentation.random_apply(
                seq,
                [
                    DataAugmentation.add_noise,
                    DataAugmentation.feature_dropout,
                    DataAugmentation.time_mask
                ],
                apply_prob=0.3
            )
        train_transform = aug_transform
        
    # 创建训练集（计算归一化统计量）
    train_dataset = CustomDataset(
        train_seq, train_lbl,
        transform=train_transform,
        normalize=normalize
    )
    
    # 获取训练集统计量用于验证/测试集
    mean, std = train_dataset.get_normalization_stats()
    
    # 验证集和测试集（使用相同的统计量）
    val_dataset = CustomDataset(
        val_seq, val_lbl,
        transform=None,
        normalize=normalize,
        mean=mean,
        std=std
    )
    
    test_dataset = CustomDataset(
        test_seq, test_lbl,
        transform=None,
        normalize=normalize,
        mean=mean,
        std=std
    )
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'normalization_stats': {'mean': mean, 'std': std}
    }


class SyntheticDataGenerator:
    """
    合成数据生成器
    用于在没有真实数据集时进行测试
    """
    
    def __init__(self,
                 sequence_length: int = 60,
                 feature_dim: int = 16,
                 n_samples_per_class: int = 100):
        """
        初始化合成数据生成器
        """
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.n_samples_per_class = n_samples_per_class
        
    def generate(self) -> Tuple[List[np.ndarray], List[int]]:
        """
        生成合成数据
        
        返回:
            (序列列表, 标签列表)
        """
        sequences = []
        labels = []
        
        np.random.seed(42)
        
        for label in range(4):
            for _ in range(self.n_samples_per_class):
                sequence = self._generate_sequence_for_class(label)
                sequences.append(sequence)
                labels.append(label)
                
        # 打乱
        indices = np.random.permutation(len(sequences))
        sequences = [sequences[i] for i in indices]
        labels = [labels[i] for i in indices]
        
        return sequences, labels
    
    def _generate_sequence_for_class(self, label: int) -> np.ndarray:
        """
        为特定类别生成序列
        
        特征索引参考:
        0: EAR
        1: PERCLOS
        2: mouth_ratio
        3: yawn_frequency
        4: head_yaw
        5: head_pitch
        6: head_roll
        7: is_eye_closed
        8: is_yawning
        9: is_abnormal_pose
        10-15: 其他特征
        """
        sequence = np.zeros((self.sequence_length, self.feature_dim), dtype=np.float32)
        
        # 基础模式
        if label == 0:
            # Normal: 高EAR，低PERCLOS，稳定头部姿态
            sequence[:, 0] = np.random.normal(0.35, 0.05, self.sequence_length)  # EAR
            sequence[:, 1] = np.random.normal(5, 3, self.sequence_length)  # PERCLOS
            sequence[:, 4] = np.random.normal(0, 5, self.sequence_length)  # yaw
            sequence[:, 5] = np.random.normal(0, 3, self.sequence_length)  # pitch
            sequence[:, 7] = 0  # eye_closed
            sequence[:, 8] = 0  # yawning
            sequence[:, 9] = 0  # abnormal_pose
            
        elif label == 1:
            # Low Fatigue: 偶尔低EAR，轻微哈欠
            sequence[:, 0] = np.random.normal(0.3, 0.08, self.sequence_length)
            sequence[:, 1] = np.random.normal(15, 8, self.sequence_length)
            
            # 随机插入一些低EAR
            low_ear_indices = np.random.choice(
                self.sequence_length, 
                size=int(self.sequence_length * 0.1),
                replace=False
            )
            sequence[low_ear_indices, 0] = np.random.normal(0.15, 0.03, len(low_ear_indices))
            
        elif label == 2:
            # Medium Fatigue: 频繁低EAR，PERCLOS升高
            sequence[:, 0] = np.random.normal(0.22, 0.1, self.sequence_length)
            sequence[:, 1] = np.random.normal(25, 10, self.sequence_length)
            sequence[:, 3] = np.random.normal(2, 1, self.sequence_length)  # yawn frequency
            
            # 更多低EAR
            low_ear_indices = np.random.choice(
                self.sequence_length,
                size=int(self.sequence_length * 0.3),
                replace=False
            )
            sequence[low_ear_indices, 0] = np.random.normal(0.12, 0.04, len(low_ear_indices))
            sequence[low_ear_indices, 7] = 1  # eye_closed
            
        else:  # label == 3
            # High Fatigue: 持续低EAR，高PERCLOS，异常头部姿态
            sequence[:, 0] = np.random.normal(0.15, 0.08, self.sequence_length)
            sequence[:, 1] = np.random.normal(40, 15, self.sequence_length)
            sequence[:, 3] = np.random.normal(4, 2, self.sequence_length)
            
            # 大量低EAR
            low_ear_indices = np.random.choice(
                self.sequence_length,
                size=int(self.sequence_length * 0.5),
                replace=False
            )
            sequence[low_ear_indices, 0] = np.random.normal(0.1, 0.03, len(low_ear_indices))
            sequence[low_ear_indices, 7] = 1
            
            # 异常头部姿态
            sequence[:, 4] = np.random.normal(0, 20, self.sequence_length)  # 大的yaw
            sequence[:, 5] = np.random.normal(15, 10, self.sequence_length)  # 低头
            sequence[:, 9] = 1  # abnormal_pose
            
        # 填充其他特征
        for i in range(10, self.feature_dim):
            sequence[:, i] = np.random.normal(0, 0.1, self.sequence_length)
            
        return np.clip(sequence, -5, 5)
