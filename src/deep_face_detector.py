import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Union
import os
import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseFaceDetector(ABC):
    """
    人脸检测器基类
    """
    
    def __init__(self, 
                 min_confidence: float = 0.5,
                 device: str = None):
        """
        初始化
        
        参数:
            min_confidence: 最小置信度阈值
            device: 计算设备 ('cpu' 或 'cuda')
        """
        self.min_confidence = min_confidence
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"使用设备: {self.device}")
        
    @abstractmethod
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸
        
        参数:
            image: 输入图像 (BGR格式)
            
        返回:
            检测结果列表，每个元素包含:
            - 'bbox': 边界框 [x1, y1, x2, y2]
            - 'confidence': 置信度
            - 'landmarks': 关键点 (可选)
        """
        pass
    
    @abstractmethod
    def draw_detections(self, 
                        image: np.ndarray, 
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果
        
        参数:
            image: 输入图像
            detections: 检测结果列表
            
        返回:
            绘制了结果的图像
        """
        pass
    
    def _preprocess_image(self, 
                          image: np.ndarray,
                          input_size: Tuple[int, int] = None,
                          normalize: bool = True,
                          mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                          std: Tuple[float, float, float] = (0.229, 0.224, 0.225)) -> torch.Tensor:
        """
        预处理图像用于深度学习模型
        
        参数:
            image: 输入图像 (BGR格式)
            input_size: 输入尺寸 (height, width)
            normalize: 是否归一化
            mean: 归一化均值
            std: 归一化标准差
            
        返回:
            预处理后的张量
        """
        # BGR转RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 调整尺寸
        if input_size is not None:
            image_rgb = cv2.resize(image_rgb, (input_size[1], input_size[0]))
            
        # 转换为float32
        image_float = image_rgb.astype(np.float32)
        
        # 归一化到 [0, 1]
        if normalize:
            image_float = image_float / 255.0
            
            # 标准化
            image_float = (image_float - mean) / std
            
        # 转换为张量 (H, W, C) -> (C, H, W)
        image_tensor = torch.from_numpy(image_float).permute(2, 0, 1).float()
        
        # 添加batch维度
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor.to(self.device)


class MTCNNFaceDetector(BaseFaceDetector):
    """
    MTCNN人脸检测器
    支持人脸检测和5点关键点定位
    """
    
    def __init__(self,
                 min_confidence: float = 0.7,
                 min_face_size: int = 20,
                 device: str = None):
        """
        初始化MTCNN检测器
        
        参数:
            min_confidence: 最小置信度
            min_face_size: 最小人脸尺寸
            device: 计算设备
        """
        super().__init__(min_confidence, device)
        self.min_face_size = min_face_size
        
        # 尝试导入MTCNN
        self.mtcnn_available = False
        self.pnet = None
        self.rnet = None
        self.onet = None
        
        try:
            from facenet_pytorch import MTCNN
            self.mtcnn = MTCNN(
                keep_all=True,
                min_face_size=min_face_size,
                device=self.device
            )
            self.mtcnn_available = True
            print("MTCNN检测器已初始化")
        except ImportError:
            print("警告: facenet_pytorch未安装，MTCNN不可用")
            print("请运行: pip install facenet-pytorch")
            
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸
        
        参数:
            image: 输入图像 (BGR格式)
            
        返回:
            检测结果列表
        """
        if not self.mtcnn_available:
            return None
            
        try:
            # BGR转RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 检测人脸
            boxes, probs, landmarks = self.mtcnn.detect(image_rgb, landmarks=True)
            
            if boxes is None or len(boxes) == 0:
                return None
                
            detections = []
            for i, (box, prob) in enumerate(zip(boxes, probs)):
                if prob < self.min_confidence:
                    continue
                    
                detection = {
                    'bbox': box.astype(int).tolist(),  # [x1, y1, x2, y2]
                    'confidence': float(prob)
                }
                
                # 添加关键点
                if landmarks is not None and i < len(landmarks):
                    detection['landmarks_5'] = landmarks[i].tolist()
                    
                detections.append(detection)
                
            return detections if detections else None
            
        except Exception as e:
            print(f"MTCNN检测错误: {e}")
            return None
            
    def draw_detections(self,
                        image: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果
        """
        image_copy = image.copy()
        
        for det in detections:
            bbox = det['bbox']
            confidence = det['confidence']
            
            # 绘制边界框
            cv2.rectangle(image_copy, 
                         (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                         (0, 255, 0), 2)
            
            # 绘制置信度
            text = f"{confidence:.2f}"
            cv2.putText(image_copy, text,
                       (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 绘制5点关键点
            if 'landmarks_5' in det:
                landmarks = det['landmarks_5']
                # 5个点: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
                colors = [(255, 0, 0), (0, 0, 255), (0, 255, 255), 
                         (255, 0, 255), (0, 255, 0)]
                for j, (x, y) in enumerate(landmarks):
                    cv2.circle(image_copy, (int(x), int(y)), 3, colors[j], -1)
                    
        return image_copy


class MediaPipeFaceDetector(BaseFaceDetector):
    """
    MediaPipe人脸检测器
    支持468点人脸网格
    """
    
    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 device: str = None):
        """
        初始化MediaPipe检测器
        
        参数:
            min_detection_confidence: 检测置信度
            min_tracking_confidence: 跟踪置信度
            device: 计算设备（MediaPipe不使用，但保持接口一致）
        """
        super().__init__(min_detection_confidence, device)
        
        try:
            import mediapipe as mp
            self.mp_face_mesh = mp.solutions.face_mesh
            self.mp_drawing = mp.solutions.drawing_utils
            
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            
            # 关键点索引定义（与原face_detection.py保持一致）
            self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
            self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
            self.MOUTH = [13, 14, 312, 78, 95, 88]
            
            print("MediaPipe Face Mesh检测器已初始化")
            
        except ImportError:
            print("警告: mediapipe未安装")
            raise
            
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸和468点关键点
        
        参数:
            image: 输入图像 (BGR格式)
            
        返回:
            检测结果列表
        """
        try:
            # BGR转RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            
            # 处理图像
            results = self.face_mesh.process(image_rgb)
            
            image_rgb.flags.writeable = True
            
            if not results.multi_face_landmarks:
                return None
                
            detections = []
            h, w, _ = image.shape
            
            for face_landmarks in results.multi_face_landmarks:
                # 提取所有468个关键点
                landmarks_468 = []
                for landmark in face_landmarks.landmark:
                    landmarks_468.append([
                        landmark.x * w,
                        landmark.y * h,
                        landmark.z  # z坐标
                    ])
                    
                # 计算边界框
                x_coords = [lm[0] for lm in landmarks_468]
                y_coords = [lm[1] for lm in landmarks_468]
                
                bbox = [
                    int(min(x_coords)),
                    int(min(y_coords)),
                    int(max(x_coords)),
                    int(max(y_coords))
                ]
                
                detection = {
                    'bbox': bbox,
                    'confidence': 1.0,  # MediaPipe不返回置信度
                    'landmarks_468': landmarks_468
                }
                
                # 提取特定区域的关键点
                # 左眼关键点
                detection['left_eye_landmarks'] = [landmarks_468[i] for i in self.LEFT_EYE]
                # 右眼关键点
                detection['right_eye_landmarks'] = [landmarks_468[i] for i in self.RIGHT_EYE]
                # 嘴巴关键点
                detection['mouth_landmarks'] = [landmarks_468[i] for i in self.MOUTH]
                
                detections.append(detection)
                
            return detections
            
        except Exception as e:
            print(f"MediaPipe检测错误: {e}")
            return None
            
    def draw_detections(self,
                        image: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果
        """
        image_copy = image.copy()
        
        for det in detections:
            bbox = det['bbox']
            
            # 绘制边界框
            cv2.rectangle(image_copy,
                         (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                         (0, 255, 0), 1)
            
            # 绘制468点关键点
            if 'landmarks_468' in det:
                landmarks = det['landmarks_468']
                
                # 绘制眼睛关键点（绿色）
                for eye_key in ['left_eye_landmarks', 'right_eye_landmarks']:
                    if eye_key in det:
                        for (x, y, z) in det[eye_key]:
                            cv2.circle(image_copy, (int(x), int(y)), 2, (0, 255, 0), -1)
                            
                # 绘制嘴巴关键点（红色）
                if 'mouth_landmarks' in det:
                    for (x, y, z) in det['mouth_landmarks']:
                        cv2.circle(image_copy, (int(x), int(y)), 2, (0, 0, 255), -1)
                        
        return image_copy
    
    def release(self):
        """
        释放资源
        """
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()


class RetinaFaceDetector(BaseFaceDetector):
    """
    RetinaFace人脸检测器（可选）
    使用PyTorch Hub或自定义实现
    """
    
    def __init__(self,
                 min_confidence: float = 0.8,
                 model_type: str = 'resnet50',
                 device: str = None):
        """
        初始化RetinaFace检测器
        
        参数:
            min_confidence: 最小置信度
            model_type: 模型类型 ('resnet50', 'mobilenet')
            device: 计算设备
        """
        super().__init__(min_confidence, device)
        self.model_type = model_type
        
        # RetinaFace需要额外的依赖
        print("注意: RetinaFace需要额外配置，建议使用MTCNN或MediaPipe")
        print("如需要使用RetinaFace，请安装insightface或使用PyTorch Hub")
        
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        RetinaFace检测（占位实现）
        """
        print("RetinaFace尚未完全实现，建议使用MTCNN或MediaPipe")
        return None
        
    def draw_detections(self, image, detections):
        return image


class DeepLearningFaceDetector:
    """
    统一的深度学习人脸检测器
    支持多种后端：MTCNN、MediaPipe、RetinaFace
    """
    
    BACKEND_MEDIAPIPE = 'mediapipe'
    BACKEND_MTCNN = 'mtcnn'
    BACKEND_RETINAFACE = 'retinaface'
    
    def __init__(self,
                 backend: str = 'mediapipe',
                 min_confidence: float = 0.5,
                 device: str = None,
                 **kwargs):
        """
        初始化深度学习人脸检测器
        
        参数:
            backend: 使用的后端 ('mediapipe', 'mtcnn', 'retinaface')
            min_confidence: 最小置信度
            device: 计算设备
            **kwargs: 传递给后端的额外参数
        """
        self.backend = backend.lower()
        self.min_confidence = min_confidence
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化检测器
        self.detector = self._init_detector(**kwargs)
        
    def _init_detector(self, **kwargs) -> BaseFaceDetector:
        """
        初始化后端检测器
        """
        if self.backend == self.BACKEND_MEDIAPIPE:
            return MediaPipeFaceDetector(
                min_detection_confidence=self.min_confidence,
                min_tracking_confidence=kwargs.get('min_tracking_confidence', 0.5),
                device=self.device
            )
        elif self.backend == self.BACKEND_MTCNN:
            return MTCNNFaceDetector(
                min_confidence=self.min_confidence,
                min_face_size=kwargs.get('min_face_size', 20),
                device=self.device
            )
        elif self.backend == self.BACKEND_RETINAFACE:
            return RetinaFaceDetector(
                min_confidence=self.min_confidence,
                model_type=kwargs.get('model_type', 'resnet50'),
                device=self.device
            )
        else:
            raise ValueError(f"不支持的后端: {self.backend}")
            
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸
        
        参数:
            image: 输入图像 (BGR格式)
            
        返回:
            检测结果列表
        """
        return self.detector.detect(image)
        
    def draw_detections(self,
                        image: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果
        """
        return self.detector.draw_detections(image, detections)
        
    def get_landmarks_468(self, detection: Dict) -> Optional[List[List[float]]]:
        """
        获取468点关键点（MediaPipe专用）
        
        参数:
            detection: 单个检测结果
            
        返回:
            468点关键点列表 [(x, y, z), ...]
        """
        return detection.get('landmarks_468')
        
    def get_landmarks_5(self, detection: Dict) -> Optional[List[List[float]]]:
        """
        获取5点关键点（MTCNN专用）
        
        参数:
            detection: 单个检测结果
            
        返回:
            5点关键点列表 [(x, y), ...]
        """
        return detection.get('landmarks_5')
        
    def get_eye_landmarks(self, detection: Dict, eye: str = 'left') -> Optional[List[List[float]]]:
        """
        获取眼睛关键点
        
        参数:
            detection: 单个检测结果
            eye: 'left' 或 'right'
            
        返回:
            眼睛关键点列表
        """
        key = f'{eye}_eye_landmarks'
        return detection.get(key)
        
    def get_mouth_landmarks(self, detection: Dict) -> Optional[List[List[float]]]:
        """
        获取嘴巴关键点
        
        参数:
            detection: 单个检测结果
            
        返回:
            嘴巴关键点列表
        """
        return detection.get('mouth_landmarks')
        
    def release(self):
        """
        释放资源
        """
        if hasattr(self.detector, 'release'):
            self.detector.release()
            
    def __del__(self):
        self.release()


# 辅助函数：从检测结果中提取用于EAR等计算的关键点
def extract_features_from_detection(detection: Dict,
                                     image_shape: Tuple[int, int]) -> Dict:
    """
    从检测结果中提取特征
    
    参数:
        detection: 检测结果
        image_shape: 图像形状 (height, width)
        
    返回:
        包含各种特征的字典
    """
    h, w = image_shape
    features = {}
    
    # 检查是否有468点关键点（MediaPipe）
    if 'landmarks_468' in detection:
        landmarks = detection['landmarks_468']
        
        # 归一化坐标（0-1范围）
        normalized_landmarks = [
            (x / w, y / h, z) for x, y, z in landmarks
        ]
        features['normalized_landmarks'] = normalized_landmarks
        
        # 提取眼睛关键点（用于EAR计算）
        # 左眼: [33, 160, 158, 133, 153, 144]
        left_eye_indices = [33, 160, 158, 133, 153, 144]
        features['left_eye'] = [normalized_landmarks[i] for i in left_eye_indices]
        
        # 右眼: [362, 385, 387, 263, 373, 380]
        right_eye_indices = [362, 385, 387, 263, 373, 380]
        features['right_eye'] = [normalized_landmarks[i] for i in right_eye_indices]
        
        # 嘴巴关键点
        # 上下嘴唇: [13, 14], 嘴角: [78, 308]
        mouth_indices = [13, 14, 78, 308]
        features['mouth'] = [normalized_landmarks[i] for i in mouth_indices]
        
        # 面部参考点
        # 额头: 10, 下巴: 152
        face_indices = [10, 152]
        features['face_reference'] = [normalized_landmarks[i] for i in face_indices]
        
    # 检查是否有5点关键点（MTCNN）
    if 'landmarks_5' in detection:
        landmarks_5 = detection['landmarks_5']
        # 归一化
        normalized_5 = [
            (x / w, y / h) for x, y in landmarks_5
        ]
        features['landmarks_5'] = normalized_5
        
        # 5个点顺序: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
        features['left_eye_5'] = normalized_5[0]
        features['right_eye_5'] = normalized_5[1]
        features['nose_5'] = normalized_5[2]
        features['left_mouth_5'] = normalized_5[3]
        features['right_mouth_5'] = normalized_5[4]
        
    return features
