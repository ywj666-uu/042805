"""
端到端像素级检测架构 - 数据集加载器
支持从视频提取ROI并构建训练序列
"""

import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
import torch
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm
import pickle

# 导入本地模块
from src.end_to_end_detector import UnifiedFaceDetector, get_primary_face
from src.roi_extractor import ROIExtractor


class EndToEndDataset(Dataset):
    """
    端到端数据集
    存储ROI序列和标签
    """
    
    def __init__(self,
                 roi_sequences: List[Dict[str, np.ndarray]],
                 labels: List[int],
                 sequence_length: int = 60,
                 transform: Optional[Callable] = None):
        """
        初始化数据集
        
        参数:
            roi_sequences: ROI序列列表，每个元素是一帧的ROI字典
            labels: 标签列表
            sequence_length: 序列长度
            transform: 变换函数
        """
        self.roi_sequences = roi_sequences
        self.labels = labels
        self.sequence_length = sequence_length
        self.transform = transform
        
        # 验证
        assert len(roi_sequences) == len(labels), \
            f"序列数量 ({len(roi_sequences)}) 与标签数量 ({len(labels)}) 不匹配"
            
    def __len__(self):
        return len(self.roi_sequences)
        
    def __getitem__(self, idx):
        roi_sequence = self.roi_sequences[idx]
        label = self.labels[idx]
        
        # 转换为张量
        tensor_sequence = {}
        for roi_type, roi_array in roi_sequence.items():
            # roi_array shape: (sequence_length, channels, height, width)
            tensor_sequence[roi_type] = torch.from_numpy(roi_array).float()
            
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return tensor_sequence, label_tensor


class VideoToROIExtractor:
    """
    视频到ROI提取器
    从视频文件提取ROI序列
    """
    
    def __init__(self,
                 face_detector: UnifiedFaceDetector = None,
                 roi_extractor: ROIExtractor = None,
                 sequence_length: int = 60,
                 step_size: int = 30,
                 roi_types: List[str] = None):
        """
        初始化视频ROI提取器
        
        参数:
            face_detector: 人脸检测器
            roi_extractor: ROI截取器
            sequence_length: 序列长度
            step_size: 滑动窗口步长
            roi_types: 要提取的ROI类型
        """
        self.face_detector = face_detector or UnifiedFaceDetector()
        self.roi_extractor = roi_extractor or ROIExtractor()
        self.sequence_length = sequence_length
        self.step_size = step_size
        self.roi_types = roi_types or [
            ROIExtractor.ROI_LEFT_EYE,
            ROIExtractor.ROI_RIGHT_EYE,
            ROIExtractor.ROI_MOUTH
        ]
        
    def extract_from_video(self,
                           video_path: str,
                           label: int,
                           max_frames: int = None,
                           frame_interval: int = 1) -> Tuple[List[Dict[str, np.ndarray]], List[int]]:
        """
        从视频提取ROI序列
        
        参数:
            video_path: 视频路径
            label: 标签
            max_frames: 最大帧数（可选）
            frame_interval: 帧间隔（用于降采样）
            
        返回:
            (ROI序列列表, 标签列表)
        """
        print(f"[视频ROI提取] 处理: {video_path}")
        
        # 打开视频
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"[视频ROI提取] 无法打开视频: {video_path}")
            return [], []
            
        # 读取所有帧（降采样）
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                frames.append(frame.copy())
                
            frame_count += 1
            
            if max_frames and len(frames) >= max_frames:
                break
                
        cap.release()
        
        print(f"[视频ROI提取] 读取了 {len(frames)} 帧")
        
        if len(frames) < self.sequence_length:
            print(f"[视频ROI提取] 警告: 帧数不足，需要 {self.sequence_length}，实际 {len(frames)}")
            return [], []
            
        # 逐帧提取ROI
        frame_rois = []  # 存储每帧的ROI
        
        for i, frame in enumerate(tqdm(frames, desc="提取ROI")):
            # 检测人脸
            detections = self.face_detector.detect(frame)
            
            if detections is None or len(detections) == 0:
                # 没有检测到人脸，跳过
                frame_rois.append(None)
                continue
                
            # 获取主要人脸
            primary_face = get_primary_face(detections)
            
            # 提取ROI
            rois = self.roi_extractor.extract_all(frame, primary_face, self.roi_types)
            
            frame_rois.append(rois)
            
        # 构建序列
        sequences = []
        sequence_labels = []
        
        n_frames = len(frame_rois)
        
        # 使用滑动窗口构建序列
        start_idx = 0
        while start_idx + self.sequence_length <= n_frames:
            # 检查这个窗口内是否有足够的有效帧
            window_rois = frame_rois[start_idx:start_idx + self.sequence_length]
            
            # 统计有效帧数
            valid_count = sum(1 for r in window_rois if r is not None)
            
            # 如果有效帧太少，跳过这个窗口
            if valid_count < self.sequence_length * 0.8:  # 至少80%有效
                start_idx += self.step_size
                continue
                
            # 构建序列张量
            sequence_data = defaultdict(list)
            
            for rois in window_rois:
                if rois is None:
                    # 缺失的帧，用前一帧填充或零填充
                    # 这里使用零填充
                    for roi_type in self.roi_types:
                        size = self._get_roi_size(roi_type)
                        channels = 1 if self.roi_extractor.grayscale else 3
                        zero_roi = np.zeros(
                            (channels, size[0], size[1]),
                            dtype=np.float32
                        )
                        sequence_data[roi_type].append(zero_roi)
                else:
                    # 有效帧
                    for roi_type in self.roi_types:
                        if roi_type in rois:
                            # ROI已经是预处理后的numpy数组
                            # 需要从 (H, W, C) 或 (H, W) 转换为 (C, H, W)
                            roi = rois[roi_type]
                            if len(roi.shape) == 3:
                                # (H, W, C) -> (C, H, W)
                                roi = np.transpose(roi, (2, 0, 1))
                            else:
                                # (H, W) -> (1, H, W)
                                roi = np.expand_dims(roi, axis=0)
                            sequence_data[roi_type].append(roi.astype(np.float32))
                        else:
                            # 缺失的ROI类型
                            size = self._get_roi_size(roi_type)
                            channels = 1 if self.roi_extractor.grayscale else 3
                            zero_roi = np.zeros(
                                (channels, size[0], size[1]),
                                dtype=np.float32
                            )
                            sequence_data[roi_type].append(zero_roi)
                            
            # 转换为numpy数组
            sequence_dict = {}
            for roi_type, roi_list in sequence_data.items():
                # roi_list shape: list of (C, H, W)
                # 转换为 (sequence_length, C, H, W)
                sequence_dict[roi_type] = np.stack(roi_list, axis=0)
                
            sequences.append(sequence_dict)
            sequence_labels.append(label)
            
            start_idx += self.step_size
            
        print(f"[视频ROI提取] 构建了 {len(sequences)} 个序列")
        
        return sequences, sequence_labels
    
    def _get_roi_size(self, roi_type: str) -> Tuple[int, int]:
        """
        获取ROI尺寸
        """
        if roi_type == ROIExtractor.ROI_LEFT_EYE or roi_type == ROIExtractor.ROI_RIGHT_EYE:
            return self.roi_extractor.eye_size
        elif roi_type == ROIExtractor.ROI_MOUTH:
            return self.roi_extractor.mouth_size
        elif roi_type == ROIExtractor.ROI_FACE:
            return self.roi_extractor.face_size
        else:
            return (64, 64)


class DatasetPreprocessor:
    """
    数据集预处理器
    从视频目录批量提取ROI并保存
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
        'low': 1,
        'medium': 2,
        'high': 3
    }
    
    def __init__(self,
                 face_detector: UnifiedFaceDetector = None,
                 roi_extractor: ROIExtractor = None,
                 sequence_length: int = 60,
                 step_size: int = 30):
        """
        初始化预处理器
        """
        self.face_detector = face_detector
        self.roi_extractor = roi_extractor
        self.sequence_length = sequence_length
        self.step_size = step_size
        
    def process_directory(self,
                          data_dir: str,
                          output_dir: str,
                          video_extensions: List[str] = None) -> Dict:
        """
        处理整个目录
        
        参数:
            data_dir: 数据目录
            output_dir: 输出目录
            video_extensions: 视频扩展名列表
            
        返回:
            处理统计信息
        """
        if video_extensions is None:
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
            
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建视频ROI提取器
        video_extractor = VideoToROIExtractor(
            face_detector=self.face_detector,
            roi_extractor=self.roi_extractor,
            sequence_length=self.sequence_length,
            step_size=self.step_size
        )
        
        # 统计
        stats = {
            'total_videos': 0,
            'total_sequences': 0,
            'label_distribution': defaultdict(int),
            'videos_processed': []
        }
        
        # 查找所有视频
        video_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in video_extensions):
                    video_files.append(os.path.join(root, file))
                    
        print(f"[数据集预处理] 找到 {len(video_files)} 个视频文件")
        
        # 处理每个视频
        all_sequences = []
        all_labels = []
        
        for video_path in tqdm(video_files, desc="处理视频"):
            # 从路径推断标签
            label = self._infer_label_from_path(video_path)
            
            # 提取ROI序列
            sequences, labels = video_extractor.extract_from_video(
                video_path, label
            )
            
            if sequences:
                all_sequences.extend(sequences)
                all_labels.extend(labels)
                
                stats['total_videos'] += 1
                stats['total_sequences'] += len(sequences)
                stats['label_distribution'][label] += len(sequences)
                stats['videos_processed'].append({
                    'path': video_path,
                    'label': label,
                    'num_sequences': len(sequences)
                })
                
        print(f"[数据集预处理] 处理完成")
        print(f"  视频数: {stats['total_videos']}")
        print(f"  序列数: {stats['total_sequences']}")
        print(f"  标签分布: {dict(stats['label_distribution'])}")
        
        # 保存
        if all_sequences:
            # 保存为pickle（因为包含numpy数组的字典）
            output_file = os.path.join(output_dir, 'end2end_dataset.pkl')
            
            with open(output_file, 'wb') as f:
                pickle.dump({
                    'sequences': all_sequences,
                    'labels': all_labels,
                    'sequence_length': self.sequence_length,
                    'roi_types': list(all_sequences[0].keys()) if all_sequences else [],
                    'stats': stats
                }, f)
                
            # 保存统计信息
            stats_file = os.path.join(output_dir, 'dataset_stats.json')
            with open(stats_file, 'w', encoding='utf-8') as f:
                # 转换defaultdict为普通dict
                stats['label_distribution'] = dict(stats['label_distribution'])
                json.dump(stats, f, indent=2, ensure_ascii=False)
                
            print(f"[数据集预处理] 数据集已保存到: {output_file}")
            
        return stats
    
    def _infer_label_from_path(self, path: str) -> int:
        """
        从路径推断标签
        """
        path_lower = path.lower()
        
        # 检查目录名
        for key, value in self.LABEL_MAPPING.items():
            if f'/{key}/' in path_lower or f'\\{key}\\' in path_lower:
                return value
                
        # 检查文件名
        for key, value in self.LABEL_MAPPING.items():
            if key in path_lower:
                return value
                
        # 默认返回正常
        return 0


def load_end2end_dataset(data_path: str) -> Tuple[List[Dict], List[int], Dict]:
    """
    加载端到端数据集
    
    参数:
        data_path: 数据集路径（.pkl文件或目录）
        
    返回:
        (序列列表, 标签列表, 元数据)
    """
    if os.path.isdir(data_path):
        pkl_file = os.path.join(data_path, 'end2end_dataset.pkl')
    else:
        pkl_file = data_path
        
    if not os.path.exists(pkl_file):
        raise FileNotFoundError(f"数据集文件不存在: {pkl_file}")
        
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
        
    sequences = data['sequences']
    labels = data['labels']
    metadata = {
        'sequence_length': data.get('sequence_length'),
        'roi_types': data.get('roi_types', []),
        'stats': data.get('stats', {})
    }
    
    print(f"[数据集加载] 加载了 {len(sequences)} 个序列")
    print(f"[数据集加载] ROI类型: {metadata['roi_types']}")
    
    return sequences, labels, metadata


def split_end2end_dataset(sequences: List[Dict],
                          labels: List[int],
                          train_ratio: float = 0.7,
                          val_ratio: float = 0.15,
                          test_ratio: float = 0.15,
                          random_seed: int = 42,
                          stratified: bool = True) -> Dict[str, Tuple]:
    """
    划分端到端数据集
    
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
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    n = len(sequences)
    indices = np.arange(n)
    
    if stratified:
        # 分层抽样
        from collections import defaultdict
        
        label_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            label_to_indices[label].append(idx)
            
        train_seq, train_lbl = [], []
        val_seq, val_lbl = [], []
        test_seq, test_lbl = [], []
        
        for label, idx_list in label_to_indices.items():
            idx_array = np.array(idx_list)
            np.random.shuffle(idx_array)
            
            n_label = len(idx_array)
            train_end = int(n_label * train_ratio)
            val_end = int(n_label * (train_ratio + val_ratio))
            
            # 训练集
            for idx in idx_array[:train_end]:
                train_seq.append(sequences[idx])
                train_lbl.append(labels[idx])
                
            # 验证集
            for idx in idx_array[train_end:val_end]:
                val_seq.append(sequences[idx])
                val_lbl.append(labels[idx])
                
            # 测试集
            for idx in idx_array[val_end:]:
                test_seq.append(sequences[idx])
                test_lbl.append(labels[idx])
    else:
        # 简单随机划分
        np.random.shuffle(indices)
        
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_seq = [sequences[i] for i in indices[:train_end]]
        train_lbl = [labels[i] for i in indices[:train_end]]
        
        val_seq = [sequences[i] for i in indices[train_end:val_end]]
        val_lbl = [labels[i] for i in indices[train_end:val_end]]
        
        test_seq = [sequences[i] for i in indices[val_end:]]
        test_lbl = [labels[i] for i in indices[val_end:]]
        
    print(f"[数据集划分]")
    print(f"  训练集: {len(train_seq)} 序列")
    print(f"  验证集: {len(val_seq)} 序列")
    print(f"  测试集: {len(test_seq)} 序列")
    
    return {
        'train': (train_seq, train_lbl),
        'val': (val_seq, val_lbl),
        'test': (test_seq, test_lbl)
    }


def create_end2end_dataloaders(split_data: Dict[str, Tuple],
                                batch_size: int = 16,
                                num_workers: int = 0) -> Dict[str, DataLoader]:
    """
    创建端到端DataLoader
    
    参数:
        split_data: 划分后的数据
        batch_size: 批次大小
        num_workers: 工作进程数
        
    返回:
        包含 'train', 'val', 'test' DataLoader 的字典
    """
    def collate_fn(batch):
        """
        自定义collate函数，处理字典类型的序列
        """
        # batch是 list of (sequence_dict, label_tensor)
        roi_types = list(batch[0][0].keys())
        
        # 按ROI类型分组
        batch_rois = {roi_type: [] for roi_type in roi_types}
        batch_labels = []
        
        for sequence_dict, label in batch:
            for roi_type in roi_types:
                batch_rois[roi_type].append(sequence_dict[roi_type])
            batch_labels.append(label)
            
        # 转换为张量
        tensor_rois = {}
        for roi_type in roi_types:
            # list of (sequence_length, C, H, W) -> (batch_size, sequence_length, C, H, W)
            tensor_rois[roi_type] = torch.tensor(
                np.stack(batch_rois[roi_type], axis=0),
                dtype=torch.float32
            )
            
        labels_tensor = torch.tensor(batch_labels, dtype=torch.long)
        
        return tensor_rois, labels_tensor
    
    dataloaders = {}
    
    for phase in ['train', 'val', 'test']:
        sequences, labels = split_data[phase]
        
        dataset = EndToEndDataset(sequences, labels)
        
        shuffle = (phase == 'train')
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn
        )
        
        dataloaders[phase] = dataloader
        
    return dataloaders


# 辅助函数：创建合成数据集用于测试
def create_synthetic_end2end_dataset(num_sequences: int = 100,
                                      sequence_length: int = 60,
                                      roi_types: List[str] = None,
                                      input_channels: int = 1) -> Tuple[List[Dict], List[int]]:
    """
    创建合成端到端数据集（用于测试）
    
    参数:
        num_sequences: 序列数量
        sequence_length: 序列长度
        roi_types: ROI类型
        input_channels: 输入通道数
        
    返回:
        (序列列表, 标签列表)
    """
    if roi_types is None:
        roi_types = ['left_eye', 'right_eye', 'mouth']
        
    # ROI尺寸
    roi_sizes = {
        'left_eye': (64, 64),
        'right_eye': (64, 64),
        'mouth': (96, 64),
        'face': (128, 128)
    }
    
    sequences = []
    labels = []
    
    np.random.seed(42)
    
    for i in range(num_sequences):
        label = np.random.randint(0, 4)
        
        sequence_dict = {}
        
        for roi_type in roi_types:
            h, w = roi_sizes.get(roi_type, (64, 64))
            
            # 创建随机ROI序列
            # 不同标签有不同的统计特性
            if label == 0:
                # 正常：明亮眼睛
                roi_data = np.random.normal(
                    0.5, 0.2,
                    (sequence_length, input_channels, h, w)
                ).astype(np.float32)
            elif label == 3:
                # 疲劳：闭眼（更暗）
                roi_data = np.random.normal(
                    0.2, 0.1,
                    (sequence_length, input_channels, h, w)
                ).astype(np.float32)
            else:
                # 中度疲劳
                roi_data = np.random.normal(
                    0.35, 0.15,
                    (sequence_length, input_channels, h, w)
                ).astype(np.float32)
                
            # 归一化到合理范围
            roi_data = np.clip(roi_data, 0, 1)
            
            sequence_dict[roi_type] = roi_data
            
        sequences.append(sequence_dict)
        labels.append(label)
        
    print(f"[合成数据集] 创建了 {num_sequences} 个序列")
    print(f"[合成数据集] ROI类型: {roi_types}")
    
    return sequences, labels
