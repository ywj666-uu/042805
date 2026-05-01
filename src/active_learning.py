"""
云端-车端协同主动学习框架
Cloud-Edge Collaborative Active Learning Framework

核心功能：
1. 难例自动挖掘（强逆光眯眼、厚重冬装遮挡等）
2. 车端难例缓存与上传
3. 云端训练与模型迭代
4. 模型版本管理与OTA更新
"""

import os
import sys
import time
import json
import uuid
import threading
import warnings
from typing import Dict, Optional, Tuple, List, Any, Union, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import deque
from datetime import datetime
from pathlib import Path
import copy

# 尝试导入依赖
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    warnings.warn("NumPy not available. Some features may be limited.")
    
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    warnings.warn("OpenCV not available. Image handling will be limited.")
    
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Deep learning features will be limited.")


class HardExampleType(Enum):
    """
    难例类型
    """
    UNKNOWN = 'unknown'
    STRONG_BACKLIGHT = 'strong_backlight'      # 强逆光
    LOW_LIGHT = 'low_light'                     # 低光照
    EXTREME_BRIGHT = 'extreme_bright'          # 极端强光
    SUNGLASSES_DARK = 'sunglasses_dark'        # 深色墨镜
    WINTER_CLOTHING_OCCLUSION = 'winter_clothing'  # 厚重冬装遮挡
    FACE_MASK = 'face_mask'                     # 口罩遮挡
    HAT_OCCLUSION = 'hat_occlusion'            # 帽子遮挡
    GLASSES_GLARE = 'glasses_glare'            # 眼镜反光
    EYE_SQUINT = 'eye_squint'                   # 眯眼
    FAST_BLINK = 'fast_blink'                   # 快速眨眼
    UNUSUAL_EYE_SHAPE = 'unusual_eye_shape'    # 异常眼型
    MOTION_BLUR = 'motion_blur'                 # 运动模糊
    LOW_CONFIDENCE = 'low_confidence'           # 低置信度
    PREDICTION_CONFLICT = 'prediction_conflict' # 多模型预测冲突


class ModelVersionStatus(Enum):
    """
    模型版本状态
    """
    DRAFT = 'draft'           # 草稿
    TESTING = 'testing'       # 测试中
    CANDIDATE = 'candidate'   # 候选版本
    DEPLOYED = 'deployed'     # 已部署
    DEPRECATED = 'deprecated' # 已废弃


@dataclass
class HardExample:
    """
    难例数据结构
    """
    # 唯一标识
    example_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    
    # 时间和位置
    timestamp: float = field(default_factory=time.time)
    location: Optional[Tuple[float, float]] = None  # (纬度, 经度)
    vehicle_id: str = ''
    
    # 类型和严重程度
    example_type: HardExampleType = HardExampleType.UNKNOWN
    severity: float = 0.0  # 0.0-1.0
    
    # 图像数据
    visible_image: Optional[np.ndarray] = None
    nir_image: Optional[np.ndarray] = None
    face_image: Optional[np.ndarray] = None
    
    # 元数据
    environment: Dict[str, Any] = field(default_factory=dict)
    # 例如: {'illumination': 'extreme', 'temperature': -10.0, 'weather': 'snow'}
    
    # 模型预测（用于对比）
    predictions: Dict[str, Any] = field(default_factory=dict)
    ground_truth: Optional[Dict[str, Any]] = None  # 可选的人工标注
    
    # 上传状态
    uploaded: bool = False
    upload_timestamp: Optional[float] = None
    
    # 用于训练的标注
    annotated: bool = False
    annotation: Optional[Dict[str, Any]] = None
    
    def to_dict(self, include_images: bool = False) -> Dict[str, Any]:
        """
        转换为字典
        
        参数:
            include_images: 是否包含图像数据
            
        返回:
            字典
        """
        result = {
            'example_id': self.example_id,
            'timestamp': self.timestamp,
            'location': self.location,
            'vehicle_id': self.vehicle_id,
            'example_type': self.example_type.value,
            'severity': self.severity,
            'environment': self.environment,
            'predictions': self.predictions,
            'ground_truth': self.ground_truth,
            'uploaded': self.uploaded,
            'upload_timestamp': self.upload_timestamp,
            'annotated': self.annotated,
            'annotation': self.annotation
        }
        
        if include_images:
            if self.visible_image is not None:
                result['visible_image_shape'] = self.visible_image.shape
            if self.nir_image is not None:
                result['nir_image_shape'] = self.nir_image.shape
                
        return result
        
    def save_to_disk(self, directory: str) -> str:
        """
        保存到磁盘
        
        参数:
            directory: 目录路径
            
        返回:
            保存路径
        """
        os.makedirs(directory, exist_ok=True)
        
        # 保存元数据
        meta_path = os.path.join(directory, f"{self.example_id}_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(include_images=True), f, indent=2, ensure_ascii=False, default=str)
            
        # 保存图像
        if self.visible_image is not None and CV2_AVAILABLE:
            vis_path = os.path.join(directory, f"{self.example_id}_visible.jpg")
            cv2.imwrite(vis_path, self.visible_image)
            
        if self.nir_image is not None and CV2_AVAILABLE:
            nir_path = os.path.join(directory, f"{self.example_id}_nir.jpg")
            cv2.imwrite(nir_path, self.nir_image)
            
        if self.face_image is not None and CV2_AVAILABLE:
            face_path = os.path.join(directory, f"{self.example_id}_face.jpg")
            cv2.imwrite(face_path, self.face_image)
            
        return meta_path
        
    @classmethod
    def load_from_disk(cls, directory: str, example_id: str) -> 'HardExample':
        """
        从磁盘加载
        
        参数:
            directory: 目录路径
            example_id: 难例ID
            
        返回:
            HardExample对象
        """
        meta_path = os.path.join(directory, f"{example_id}_meta.json")
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
            
        # 创建对象
        example = cls(
            example_id=meta['example_id'],
            timestamp=meta['timestamp'],
            location=tuple(meta['location']) if meta['location'] else None,
            vehicle_id=meta.get('vehicle_id', ''),
            example_type=HardExampleType(meta['example_type']),
            severity=meta['severity'],
            environment=meta.get('environment', {}),
            predictions=meta.get('predictions', {}),
            ground_truth=meta.get('ground_truth'),
            uploaded=meta.get('uploaded', False),
            upload_timestamp=meta.get('upload_timestamp'),
            annotated=meta.get('annotated', False),
            annotation=meta.get('annotation')
        )
        
        # 加载图像
        if CV2_AVAILABLE:
            vis_path = os.path.join(directory, f"{example_id}_visible.jpg")
            if os.path.exists(vis_path):
                example.visible_image = cv2.imread(vis_path)
                
            nir_path = os.path.join(directory, f"{example_id}_nir.jpg")
            if os.path.exists(nir_path):
                example.nir_image = cv2.imread(nir_path)
                
            face_path = os.path.join(directory, f"{example_id}_face.jpg")
            if os.path.exists(face_path):
                example.face_image = cv2.imread(face_path)
                
        return example


@dataclass
class ModelVersion:
    """
    模型版本
    """
    version_id: str = field(default_factory=lambda: f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    model_name: str = ''
    
    # 版本信息
    status: ModelVersionStatus = ModelVersionStatus.DRAFT
    created_at: float = field(default_factory=time.time)
    description: str = ''
    
    # 性能指标
    metrics: Dict[str, float] = field(default_factory=dict)
    # 例如: {'accuracy': 0.95, 'precision': 0.93, 'recall': 0.91, 'fps': 35.0}
    
    # 训练信息
    training_dataset_size: int = 0
    hard_examples_used: List[str] = field(default_factory=list)
    parent_version: Optional[str] = None  # 父版本
    
    # 部署信息
    deployed_at: Optional[float] = None
    deployed_vehicles: List[str] = field(default_factory=list)
    
    # 文件路径
    model_path: str = ''
    onnx_path: str = ''
    tensorrt_path: str = ''
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'version_id': self.version_id,
            'model_name': self.model_name,
            'status': self.status.value,
            'created_at': self.created_at,
            'description': self.description,
            'metrics': self.metrics,
            'training_dataset_size': self.training_dataset_size,
            'hard_examples_used': self.hard_examples_used,
            'parent_version': self.parent_version,
            'deployed_at': self.deployed_at,
            'deployed_vehicles': self.deployed_vehicles,
            'model_path': self.model_path,
            'onnx_path': self.onnx_path,
            'tensorrt_path': self.tensorrt_path
        }


class HardExampleMiner:
    """
    难例挖掘器
    自动识别和挖掘难例
    """
    
    # 默认难例阈值
    DEFAULT_THRESHOLDS = {
        'confidence_low': 0.4,           # 低置信度阈值
        'confidence_high': 0.95,          # 极高置信度（用于对比）
        'prediction_conflict_ratio': 0.3,  # 预测冲突比例
        'illumination_extreme_low': 0.1,   # 极端低光照评分
        'illumination_extreme_high': 0.95, # 极端高光照评分
        'severity_threshold': 0.5          # 严重程度阈值
    }
    
    def __init__(self,
                 thresholds: Optional[Dict[str, float]] = None,
                 max_cache_size: int = 1000,
                 vehicle_id: str = ''):
        """
        初始化难例挖掘器
        
        参数:
            thresholds: 阈值配置
            max_cache_size: 最大缓存大小
            vehicle_id: 车辆ID
        """
        self.thresholds = {**self.DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.max_cache_size = max_cache_size
        self.vehicle_id = vehicle_id
        
        # 难例缓存
        self._hard_examples: deque = deque(maxlen=max_cache_size)
        
        # 预测历史（用于检测预测冲突）
        self._prediction_history: deque = deque(maxlen=100)
        
        # 统计
        self._total_examples_found = 0
        self._examples_by_type: Dict[HardExampleType, int] = {}
        
        print(f"[难例挖掘器] 初始化完成")
        print(f"[难例挖掘器] 车辆ID: {vehicle_id}")
        print(f"[难例挖掘器] 最大缓存: {max_cache_size}")
        
    def check_low_confidence(self,
                              confidence: float,
                              predictions: Dict[str, Any],
                              visible_image: Optional[np.ndarray] = None,
                              nir_image: Optional[np.ndarray] = None,
                              environment: Optional[Dict[str, Any]] = None) -> Optional[HardExample]:
        """
        检测低置信度难例
        
        参数:
            confidence: 置信度
            predictions: 预测结果
            visible_image: 可见光图像
            nir_image: NIR图像
            environment: 环境信息
            
        返回:
            HardExample或None
        """
        if confidence >= self.thresholds['confidence_low']:
            return None
            
        # 低置信度，可能是难例
        example = HardExample(
            vehicle_id=self.vehicle_id,
            example_type=HardExampleType.LOW_CONFIDENCE,
            severity=1.0 - confidence,
            visible_image=visible_image.copy() if visible_image is not None else None,
            nir_image=nir_image.copy() if nir_image is not None else None,
            environment=environment or {},
            predictions=copy.deepcopy(predictions)
        )
        
        return example
        
    def check_extreme_illumination(self,
                                     illumination_score: float,
                                     visible_image: Optional[np.ndarray] = None,
                                     nir_image: Optional[np.ndarray] = None,
                                     environment: Optional[Dict[str, Any]] = None) -> Optional[HardExample]:
        """
        检测极端光照难例
        
        参数:
            illumination_score: 光照评分 (0.0-1.0, 0=最暗, 1=最亮)
            visible_image: 可见光图像
            nir_image: NIR图像
            environment: 环境信息
            
        返回:
            HardExample或None
        """
        example_type = None
        severity = 0.0
        
        if illumination_score <= self.thresholds['illumination_extreme_low']:
            # 极端低光照
            example_type = HardExampleType.LOW_LIGHT
            severity = 1.0 - (illumination_score / self.thresholds['illumination_extreme_low'])
            
        elif illumination_score >= self.thresholds['illumination_extreme_high']:
            # 极端强光/逆光
            example_type = HardExampleType.STRONG_BACKLIGHT
            severity = (illumination_score - self.thresholds['illumination_extreme_high']) / (1.0 - self.thresholds['illumination_extreme_high'])
            
        if example_type is None:
            return None
            
        example = HardExample(
            vehicle_id=self.vehicle_id,
            example_type=example_type,
            severity=min(severity, 1.0),
            visible_image=visible_image.copy() if visible_image is not None else None,
            nir_image=nir_image.copy() if nir_image is not None else None,
            environment=environment or {},
            predictions={'illumination_score': illumination_score}
        )
        
        return example
        
    def check_prediction_conflict(self,
                                    current_predictions: Dict[str, Any],
                                    visible_image: Optional[np.ndarray] = None,
                                    nir_image: Optional[np.ndarray] = None,
                                    environment: Optional[Dict[str, Any]] = None) -> Optional[HardExample]:
        """
        检测预测冲突（多模型或时序上的预测不一致）
        
        参数:
            current_predictions: 当前预测
            visible_image: 可见光图像
            nir_image: NIR图像
            environment: 环境信息
            
        返回:
            HardExample或None
        """
        if len(self._prediction_history) < 5:
            self._prediction_history.append(copy.deepcopy(current_predictions))
            return None
            
        # 比较当前预测与历史预测
        current_state = current_predictions.get('eye_state', 'unknown')
        current_openness = current_predictions.get('openness', 0.5)
        
        # 统计历史预测
        state_counts = {}
        openness_values = []
        
        for hist in self._prediction_history:
            state = hist.get('eye_state', 'unknown')
            state_counts[state] = state_counts.get(state, 0) + 1
            openness_values.append(hist.get('openness', 0.5))
            
        # 检测状态突变
        most_common_state = max(state_counts.items(), key=lambda x: x[1])[0] if state_counts else 'unknown'
        state_ratio = state_counts.get(most_common_state, 0) / len(self._prediction_history)
        
        # 检测 openness 突变
        mean_openness = np.mean(openness_values) if NUMPY_AVAILABLE and openness_values else 0.5
        openness_diff = abs(current_openness - mean_openness)
        
        # 判断是否冲突
        is_conflict = False
        conflict_reason = []
        
        if state_ratio < (1.0 - self.thresholds['prediction_conflict_ratio']):
            # 状态不一致
            is_conflict = True
            conflict_reason.append(f"状态不一致: {state_counts}")
            
        if openness_diff > 0.4:
            # openness 突变
            is_conflict = True
            conflict_reason.append(f"openness突变: {current_openness:.2f} vs 平均{mean_openness:.2f}")
            
        # 更新历史
        self._prediction_history.append(copy.deepcopy(current_predictions))
        
        if not is_conflict:
            return None
            
        example = HardExample(
            vehicle_id=self.vehicle_id,
            example_type=HardExampleType.PREDICTION_CONFLICT,
            severity=min(1.0, state_ratio * 0.5 + openness_diff * 0.5),
            visible_image=visible_image.copy() if visible_image is not None else None,
            nir_image=nir_image.copy() if nir_image is not None else None,
            environment=environment or {},
            predictions={
                'current': current_predictions,
                'history_stats': {
                    'state_counts': state_counts,
                    'mean_openness': float(mean_openness),
                    'conflict_reason': conflict_reason
                }
            }
        )
        
        return example
        
    def check_winter_occlusion(self,
                                 face_image: np.ndarray,
                                 environment: Optional[Dict[str, Any]] = None,
                                 visible_image: Optional[np.ndarray] = None,
                                 nir_image: Optional[np.ndarray] = None) -> Optional[HardExample]:
        """
        检测厚重冬装遮挡（长春冬季常见）
        
        参数:
            face_image: 面部图像
            environment: 环境信息（温度等）
            visible_image: 可见光图像
            nir_image: NIR图像
            
        返回:
            HardExample或None
        """
        if face_image is None:
            return None
            
        # 检查温度（如果有）
        temperature = environment.get('temperature', 10.0) if environment else 10.0
        
        # 简单的遮挡检测（基于图像特征）
        # 实际应用中可能需要更复杂的模型
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY) if CV2_AVAILABLE else face_image[:, :, 0]
        else:
            gray = face_image
            
        # 计算纹理和边缘
        if CV2_AVAILABLE:
            edges = cv2.Canny(gray, 30, 100)
            edge_density = np.sum(edges > 0) / gray.size if NUMPY_AVAILABLE else 0.1
            contrast = np.std(gray) if NUMPY_AVAILABLE else 30.0
            
            # 低边缘密度 + 低对比度可能是遮挡
            occlusion_score = 0.0
            if edge_density < 0.05:
                occlusion_score += 0.5
            if contrast < 20:
                occlusion_score += 0.3
                
            # 低温增加权重（冬季更可能有遮挡）
            if temperature < 0:
                occlusion_score += 0.2
                
            if occlusion_score >= self.thresholds['severity_threshold']:
                example = HardExample(
                    vehicle_id=self.vehicle_id,
                    example_type=HardExampleType.WINTER_CLOTHING_OCCLUSION,
                    severity=min(occlusion_score, 1.0),
                    visible_image=visible_image.copy() if visible_image is not None else None,
                    nir_image=nir_image.copy() if nir_image is not None else None,
                    face_image=face_image.copy(),
                    environment=environment or {},
                    predictions={
                        'temperature': temperature,
                        'edge_density': float(edge_density),
                        'contrast': float(contrast),
                        'occlusion_score': float(occlusion_score)
                    }
                )
                return example
                
        return None
        
    def add_example(self, example: HardExample) -> bool:
        """
        添加难例到缓存
        
        参数:
            example: 难例
            
        返回:
            是否成功添加
        """
        if example is None:
            return False
            
        # 检查是否已存在（简单去重）
        for existing in self._hard_examples:
            if existing.example_id == example.example_id:
                return False
                
        # 添加到缓存
        self._hard_examples.append(example)
        self._total_examples_found += 1
        
        # 更新统计
        example_type = example.example_type
        self._examples_by_type[example_type] = self._examples_by_type.get(example_type, 0) + 1
        
        return True
        
    def mine_and_add(self,
                      confidence: float,
                      predictions: Dict[str, Any],
                      visible_image: Optional[np.ndarray] = None,
                      nir_image: Optional[np.ndarray] = None,
                      face_image: Optional[np.ndarray] = None,
                      environment: Optional[Dict[str, Any]] = None) -> List[HardExample]:
        """
        执行难例挖掘并添加到缓存
        
        参数:
            confidence: 置信度
            predictions: 预测结果
            visible_image: 可见光图像
            nir_image: NIR图像
            face_image: 面部图像
            environment: 环境信息
            
        返回:
            挖掘到的难例列表
        """
        found_examples = []
        
        # 1. 低置信度检测
        example = self.check_low_confidence(
            confidence, predictions, visible_image, nir_image, environment
        )
        if example:
            self.add_example(example)
            found_examples.append(example)
            
        # 2. 极端光照检测
        illumination_score = environment.get('illumination_score', 0.5) if environment else 0.5
        example = self.check_extreme_illumination(
            illumination_score, visible_image, nir_image, environment
        )
        if example:
            self.add_example(example)
            found_examples.append(example)
            
        # 3. 预测冲突检测
        example = self.check_prediction_conflict(
            predictions, visible_image, nir_image, environment
        )
        if example:
            self.add_example(example)
            found_examples.append(example)
            
        # 4. 冬季遮挡检测
        if face_image is not None:
            example = self.check_winter_occlusion(
                face_image, environment, visible_image, nir_image
            )
            if example:
                self.add_example(example)
                found_examples.append(example)
                
        return found_examples
        
    def get_pending_examples(self, uploaded: bool = False) -> List[HardExample]:
        """
        获取待上传/待处理的难例
        
        参数:
            uploaded: 是否获取已上传的
            
        返回:
            难例列表
        """
        return [ex for ex in self._hard_examples if ex.uploaded == uploaded]
        
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        返回:
            统计字典
        """
        return {
            'total_examples_found': self._total_examples_found,
            'current_cache_size': len(self._hard_examples),
            'max_cache_size': self.max_cache_size,
            'examples_by_type': {k.value: v for k, v in self._examples_by_type.items()},
            'pending_upload': len(self.get_pending_examples(uploaded=False))
        }
        
    def clear_cache(self):
        """
        清空缓存
        """
        self._hard_examples.clear()
        self._prediction_history.clear()
        print(f"[难例挖掘器] 缓存已清空")


class CloudEdgeCoordinator:
    """
    云端-车端协同控制器
    管理难例上传、模型下载、版本管理
    """
    
    def __init__(self,
                 vehicle_id: str,
                 cache_directory: str = './edge_cache',
                 cloud_endpoint: str = '',
                 upload_interval: int = 300,  # 5分钟
                 max_upload_batch: int = 50):
        """
        初始化协同控制器
        
        参数:
            vehicle_id: 车辆ID
            cache_directory: 本地缓存目录
            cloud_endpoint: 云端端点
            upload_interval: 上传间隔（秒）
            max_upload_batch: 每批最大上传数量
        """
        self.vehicle_id = vehicle_id
        self.cache_directory = cache_directory
        self.cloud_endpoint = cloud_endpoint
        self.upload_interval = upload_interval
        self.max_upload_batch = max_upload_batch
        
        # 创建缓存目录
        os.makedirs(cache_directory, exist_ok=True)
        self.hard_example_dir = os.path.join(cache_directory, 'hard_examples')
        self.model_cache_dir = os.path.join(cache_directory, 'models')
        os.makedirs(self.hard_example_dir, exist_ok=True)
        os.makedirs(self.model_cache_dir, exist_ok=True)
        
        # 难例挖掘器
        self.hard_example_miner = HardExampleMiner(vehicle_id=vehicle_id)
        
        # 当前模型版本
        self.current_model_version: Optional[ModelVersion] = None
        self.available_models: Dict[str, ModelVersion] = {}
        
        # 上传状态
        self._last_upload_time = 0.0
        self._total_uploaded = 0
        
        # 后台上传线程
        self._upload_thread: Optional[threading.Thread] = None
        self._running = False
        
        print(f"[云端-车端协同控制器] 初始化完成")
        print(f"[云端-车端协同控制器] 车辆ID: {vehicle_id}")
        print(f"[云端-车端协同控制器] 缓存目录: {cache_directory}")
        
    def save_hard_example_locally(self, example: HardExample) -> str:
        """
        保存难例到本地缓存
        
        参数:
            example: 难例
            
        返回:
            保存路径
        """
        path = example.save_to_disk(self.hard_example_dir)
        print(f"[云端-车端协同控制器] 难例已保存: {example.example_id}")
        return path
        
    def upload_hard_example(self, example: HardExample) -> bool:
        """
        上传难例到云端
        
        参数:
            example: 难例
            
        返回:
            是否成功
        """
        if not self.cloud_endpoint:
            # 没有云端端点，标记为已上传（模拟）
            example.uploaded = True
            example.upload_timestamp = time.time()
            self._total_uploaded += 1
            print(f"[云端-车端协同控制器] 模拟上传: {example.example_id}")
            return True
            
        # 实际上传逻辑（示例）
        try:
            # 这里应该是实际的HTTP请求或其他通信方式
            # data = example.to_dict(include_images=True)
            # response = requests.post(f"{self.cloud_endpoint}/upload", json=data)
            
            example.uploaded = True
            example.upload_timestamp = time.time()
            self._total_uploaded += 1
            print(f"[云端-车端协同控制器] 上传成功: {example.example_id}")
            return True
            
        except Exception as e:
            print(f"[云端-车端协同控制器] 上传失败: {e}")
            return False
            
    def upload_pending_examples(self) -> int:
        """
        上传所有待上传的难例
        
        返回:
            成功上传的数量
        """
        pending = self.hard_example_miner.get_pending_examples(uploaded=False)
        if not pending:
            return 0
            
        # 分批上传
        batch = pending[:self.max_upload_batch]
        success_count = 0
        
        for example in batch:
            # 先保存到本地
            self.save_hard_example_locally(example)
            
            # 然后上传
            if self.upload_hard_example(example):
                success_count += 1
                
        self._last_upload_time = time.time()
        
        print(f"[云端-车端协同控制器] 上传完成: {success_count}/{len(batch)}")
        return success_count
        
    def check_for_model_updates(self) -> Optional[ModelVersion]:
        """
        检查云端是否有模型更新
        
        返回:
            新版本ModelVersion或None
        """
        if not self.cloud_endpoint:
            # 没有云端端点，返回None
            return None
            
        # 实际检查逻辑（示例）
        # response = requests.get(f"{self.cloud_endpoint}/models/latest?vehicle_id={self.vehicle_id}")
        # data = response.json()
        
        return None
        
    def download_model(self, version: ModelVersion) -> bool:
        """
        下载模型
        
        参数:
            version: 模型版本
            
        返回:
            是否成功
        """
        if not self.cloud_endpoint:
            # 模拟下载
            print(f"[云端-车端协同控制器] 模拟下载模型: {version.version_id}")
            self.available_models[version.version_id] = version
            return True
            
        # 实际下载逻辑
        return False
        
    def deploy_model(self, version_id: str) -> bool:
        """
        部署模型版本
        
        参数:
            version_id: 版本ID
            
        返回:
            是否成功
        """
        if version_id not in self.available_models:
            print(f"[云端-车端协同控制器] 模型版本不存在: {version_id}")
            return False
            
        self.current_model_version = self.available_models[version_id]
        print(f"[云端-车端协同控制器] 模型已部署: {version_id}")
        return True
        
    def start_background_upload(self):
        """
        启动后台上传线程
        """
        if self._running:
            return
            
        self._running = True
        
        def upload_loop():
            while self._running:
                try:
                    # 检查是否到了上传时间
                    current_time = time.time()
                    if current_time - self._last_upload_time >= self.upload_interval:
                        self.upload_pending_examples()
                        
                    # 检查模型更新
                    new_version = self.check_for_model_updates()
                    if new_version:
                        self.download_model(new_version)
                        
                except Exception as e:
                    print(f"[云端-车端协同控制器] 后台任务错误: {e}")
                    
                # 休眠
                time.sleep(10)
                
        self._upload_thread = threading.Thread(target=upload_loop, daemon=True)
        self._upload_thread.start()
        print(f"[云端-车端协同控制器] 后台上传线程已启动")
        
    def stop_background_upload(self):
        """
        停止后台上传线程
        """
        self._running = False
        if self._upload_thread:
            self._upload_thread.join(timeout=5.0)
        print(f"[云端-车端协同控制器] 后台上传线程已停止")
        
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        返回:
            统计字典
        """
        miner_stats = self.hard_example_miner.get_stats()
        
        return {
            'vehicle_id': self.vehicle_id,
            'total_uploaded': self._total_uploaded,
            'last_upload_time': self._last_upload_time,
            'current_model_version': self.current_model_version.version_id if self.current_model_version else None,
            'available_models': list(self.available_models.keys()),
            'hard_example_miner': miner_stats
        }


class GANDataAugmentor:
    """
    GAN数据增强器
    利用GAN生成对抗样本扩充数据集
    """
    
    def __init__(self,
                 generator_path: Optional[str] = None,
                 device: str = 'cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu'):
        """
        初始化GAN数据增强器
        
        参数:
            generator_path: 生成器模型路径
            device: 计算设备
        """
        self.device = device
        self.generator: Optional[nn.Module] = None
        
        # 加载模型
        if generator_path and os.path.exists(generator_path) and TORCH_AVAILABLE:
            self._load_generator(generator_path)
            
        print(f"[GAN数据增强器] 初始化完成")
        print(f"[GAN数据增强器] 设备: {device}")
        
    def _load_generator(self, path: str):
        """
        加载生成器
        """
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            # 这里需要根据实际模型结构加载
            # 示例:
            # self.generator = Generator()
            # self.generator.load_state_dict(checkpoint)
            # self.generator.to(self.device)
            # self.generator.eval()
            
            print(f"[GAN数据增强器] 生成器已加载: {path}")
        except Exception as e:
            print(f"[GAN数据增强器] 生成器加载失败: {e}")
            
    def generate_from_hard_example(self,
                                     example: HardExample,
                                     num_variations: int = 5) -> List[Dict[str, Any]]:
        """
        从难例生成对抗样本
        
        参数:
            example: 难例
            num_variations: 生成变体数量
            
        返回:
            生成样本列表
        """
        generated = []
        
        # 如果没有生成器，使用简单的数据增强
        if self.generator is None:
            # 传统数据增强
            if example.visible_image is not None and CV2_AVAILABLE:
                for i in range(num_variations):
                    augmented = self._simple_augment(example.visible_image)
                    generated.append({
                        'type': 'simple_augment',
                        'source_example_id': example.example_id,
                        'image': augmented,
                        'original_type': example.example_type.value,
                        'environment': example.environment
                    })
                    
            print(f"[GAN数据增强器] 使用简单增强生成 {len(generated)} 个样本")
            return generated
            
        # 使用GAN生成
        # 这里需要根据实际模型实现
        print(f"[GAN数据增强器] 使用GAN生成样本")
        
        return generated
        
    def _simple_augment(self, image: np.ndarray) -> np.ndarray:
        """
        简单的数据增强（当没有GAN时使用）
        
        参数:
            image: 输入图像
            
        返回:
            增强后的图像
        """
        if not CV2_AVAILABLE or not NUMPY_AVAILABLE:
            return image.copy()
            
        augmented = image.copy()
        h, w = augmented.shape[:2]
        
        # 随机选择增强方式
        augmentation_type = np.random.choice(['brightness', 'contrast', 'noise', 'rotate'])
        
        if augmentation_type == 'brightness':
            # 亮度调整
            factor = np.random.uniform(0.7, 1.3)
            augmented = np.clip(augmented.astype(np.float32) * factor, 0, 255).astype(np.uint8)
            
        elif augmentation_type == 'contrast':
            # 对比度调整
            factor = np.random.uniform(0.8, 1.2)
            mean = np.mean(augmented)
            augmented = np.clip(mean + (augmented.astype(np.float32) - mean) * factor, 0, 255).astype(np.uint8)
            
        elif augmentation_type == 'noise':
            # 添加高斯噪声
            noise = np.random.normal(0, 10, augmented.shape).astype(np.float32)
            augmented = np.clip(augmented.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            
        elif augmentation_type == 'rotate':
            # 小角度旋转
            angle = np.random.uniform(-5, 5)
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            augmented = cv2.warpAffine(augmented, M, (w, h))
            
        return augmented
        
    def augment_dataset(self,
                        hard_examples: List[HardExample],
                        augmentations_per_example: int = 5) -> List[Dict[str, Any]]:
        """
        扩充数据集
        
        参数:
            hard_examples: 难例列表
            augmentations_per_example: 每个难例的增强数量
            
        返回:
            扩充后的数据集
        """
        augmented_dataset = []
        
        for example in hard_examples:
            # 原始样本
            if example.visible_image is not None:
                augmented_dataset.append({
                    'type': 'original',
                    'example_id': example.example_id,
                    'image': example.visible_image.copy(),
                    'image_type': 'visible',
                    'example_type': example.example_type.value,
                    'environment': example.environment,
                    'annotations': example.annotation
                })
                
            if example.nir_image is not None:
                augmented_dataset.append({
                    'type': 'original',
                    'example_id': example.example_id,
                    'image': example.nir_image.copy(),
                    'image_type': 'nir',
                    'example_type': example.example_type.value,
                    'environment': example.environment,
                    'annotations': example.annotation
                })
                
            # 生成增强样本
            variations = self.generate_from_hard_example(example, augmentations_per_example)
            augmented_dataset.extend(variations)
            
        print(f"[GAN数据增强器] 数据集扩充完成: {len(augmented_dataset)} 个样本")
        return augmented_dataset


# 主动学习闭环的完整流程说明
"""
主动学习闭环 (Active Learning Loop)

┌─────────────────────────────────────────────────────────────────────────────┐
│                              车端 (Edge)                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────┐     ┌──────────────────┐     ┌────────────────────────┐  │
│  │   模型推理   │────▶│  难例挖掘器      │────▶│   本地缓存             │  │
│  │  (inference)│     │(HardExampleMiner)│     │(HardExample缓存)       │  │
│  └─────────────┘     └──────────────────┘     └────────────────────────┘  │
│         ▲                                              │                     │
│         │                                              │                     │
│         │                                              ▼                     │
│  ┌──────────────────┐                     ┌────────────────────────┐      │
│  │   OTA模型更新     │◀────────────────────│   后台上传线程          │      │
│  │  (模型部署)       │                     │(CloudEdgeCoordinator)   │      │
│  └──────────────────┘                     └────────────────────────┘      │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              │ 难例上传 (HTTP/MQTT/5G)
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              云端 (Cloud)                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐  │
│  │   难例接收        │────▶│  数据标注平台    │────▶│  GAN数据增强      │  │
│  │  (接收车端数据)   │     │  (人工/半自动)   │     │  (扩充数据集)     │  │
│  └──────────────────┘     └──────────────────┘     └──────────────────┘  │
│                                                                              │
│  ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐  │
│  │   模型训练        │◀────│  数据集管理      │◀────│  版本管理         │  │
│  │  (重训练/微调)    │     │  (原始+增强数据)  │     │  (ModelVersion)  │  │
│  └──────────────────┘     └──────────────────┘     └──────────────────┘  │
│         │                                                                      │
│         ▼                                                                      │
│  ┌──────────────────┐                                                         │
│  │   模型评估        │                                                         │
│  │  (验证集测试)     │                                                         │
│  └──────────────────┘                                                         │
│         │                                                                      │
│         ▼                                                                      │
│  ┌──────────────────┐                                                         │
│  │   OTA发布        │──────────────────────────────────────────────────────▶│
│  │  (推送到车端)     │                                                         │
│  └──────────────────┘                                                         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

关键组件：
1. HardExampleMiner: 车端难例自动挖掘
2. CloudEdgeCoordinator: 云端-车端协同（上传/下载）
3. GANDataAugmentor: 云端数据增强

针对长春地域特点的难例类型：
- STRONG_BACKLIGHT: 强逆光（冬季晴天常见）
- LOW_LIGHT: 低光照（冬季昼短夜长）
- WINTER_CLOTHING_OCCLUSION: 厚重冬装遮挡
- EXTREME_BRIGHT: 冰雪反射强光
"""
