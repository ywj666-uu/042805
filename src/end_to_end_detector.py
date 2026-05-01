"""
端到端像素级检测架构 - 人脸和关键点检测器
支持:
- YOLOv8-Face (推荐，用于人脸检测和关键点定位)
- MTCNN (备选，5点关键点)
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import torch
from abc import ABC, abstractmethod


class BaseFaceDetector(ABC):
    """
    人脸检测器基类（端到端版本）
    """
    
    def __init__(self,
                 device: str = None,
                 min_confidence: float = 0.5):
        """
        初始化
        
        参数:
            device: 计算设备 ('cpu' 或 'cuda')
            min_confidence: 最小置信度阈值
        """
        self.min_confidence = min_confidence
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"[检测器] 设备: {self.device}")
        
    @abstractmethod
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸和关键点
        
        参数:
            image: 输入图像 (BGR格式, HWC)
            
        返回:
            检测结果列表，每个元素包含:
            - 'bbox': 人脸边界框 [x1, y1, x2, y2]
            - 'confidence': 置信度
            - 'landmarks': 关键点字典，包含:
                - 'left_eye': (x, y)
                - 'right_eye': (x, y)
                - 'nose': (x, y)
                - 'left_mouth': (x, y)
                - 'right_mouth': (x, y)
                - (可选) 更多关键点用于更精细的ROI截取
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
    
    def _preprocess_yolo(self, 
                         image: np.ndarray,
                         input_size: Tuple[int, int] = (640, 640)) -> Tuple[torch.Tensor, float]:
        """
        YOLO风格的图像预处理
        
        参数:
            image: 输入图像 (BGR)
            input_size: 输入尺寸
            
        返回:
            (预处理后的张量, 缩放比例)
        """
        h, w = image.shape[:2]
        
        # 计算缩放比例
        scale = min(input_size[0] / h, input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # 调整尺寸
        resized = cv2.resize(image, (new_w, new_h))
        
        # 填充到输入尺寸
        pad_h = input_size[0] - new_h
        pad_w = input_size[1] - new_w
        
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # BGR转RGB, HWC转CHW, 归一化
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(padded).float().permute(2, 0, 1) / 255.0
        
        # 添加batch维度
        tensor = tensor.unsqueeze(0).to(self.device)
        
        return tensor, scale
    
    def _scale_coords(self,
                      coords: np.ndarray,
                      input_size: Tuple[int, int],
                      original_size: Tuple[int, int]) -> np.ndarray:
        """
        将坐标从输入尺寸缩放回原始图像尺寸
        
        参数:
            coords: 坐标数组 (N, 2) 或 (N, 4)
            input_size: 输入尺寸 (h, w)
            original_size: 原始尺寸 (h, w)
            
        返回:
            缩放后的坐标
        """
        coords = coords.copy()
        h, w = original_size
        input_h, input_w = input_size
        
        # 计算缩放比例
        scale = min(input_h / h, input_w / w)
        
        # 计算填充
        new_h, new_w = int(h * scale), int(w * scale)
        pad_h = input_h - new_h
        pad_w = input_w - new_w
        
        # 减去填充并缩放
        coords[..., 0] = (coords[..., 0] - pad_w // 2) / scale
        coords[..., 1] = (coords[..., 1] - pad_h // 2) / scale
        
        # 限制在图像范围内
        coords[..., 0] = np.clip(coords[..., 0], 0, w)
        coords[..., 1] = np.clip(coords[..., 1], 0, h)
        
        return coords


class YOLOv8FaceDetector(BaseFaceDetector):
    """
    YOLOv8-Face人脸检测器
    支持人脸检测和5点/更多关键点检测
    """
    
    def __init__(self,
                 model_path: str = None,
                 model_size: str = 'n',  # n, s, m, l, x
                 device: str = None,
                 min_confidence: float = 0.5,
                 nms_threshold: float = 0.45):
        """
        初始化YOLOv8-Face检测器
        
        参数:
            model_path: 自定义模型路径
            model_size: 模型大小 ('n', 's', 'm', 'l', 'x')
            device: 计算设备
            min_confidence: 最小置信度
            nms_threshold: NMS阈值
        """
        super().__init__(device, min_confidence)
        self.nms_threshold = nms_threshold
        self.model_size = model_size
        self.model = None
        
        # 尝试导入ultralytics
        self._load_model(model_path)
        
    def _load_model(self, model_path: str = None):
        """
        加载YOLOv8模型
        """
        try:
            from ultralytics import YOLO
            
            if model_path and os.path.exists(model_path):
                # 加载自定义模型
                print(f"[YOLOv8-Face] 加载自定义模型: {model_path}")
                self.model = YOLO(model_path)
            else:
                # 尝试加载人脸检测模型或通用YOLOv8
                # 注意：标准YOLOv8没有人脸关键点，这里使用默认配置
                # 用户可以通过model_path提供专门的人脸模型
                model_name = f'yolov8{self.model_size}-face.pt'
                
                print(f"[YOLOv8-Face] 尝试加载模型: {model_name}")
                print(f"[YOLOv8-Face] 提示: 如果没有专门的人脸模型，可以使用标准YOLOv8进行人脸检测")
                print(f"[YOLOv8-Face] 或者使用MTCNN作为备选检测器")
                
                # 尝试加载标准YOLOv8（仅用于人脸检测，没有关键点）
                try:
                    standard_model = f'yolov8{self.model_size}.pt'
                    self.model = YOLO(standard_model)
                    print(f"[YOLOv8-Face] 已加载标准YOLOv8模型: {standard_model}")
                    print(f"[YOLOv8-Face] 注意: 标准YOLOv8没有人脸关键点，将仅用于人脸检测")
                except Exception as e:
                    print(f"[YOLOv8-Face] 无法加载模型: {e}")
                    print(f"[YOLOv8-Face] 将使用MTCNN作为备选")
                    raise
                    
            self.model.to(self.device)
            print(f"[YOLOv8-Face] 检测器初始化完成")
            
        except ImportError:
            print(f"[YOLOv8-Face] ultralytics未安装")
            print(f"[YOLOv8-Face] 请运行: pip install ultralytics")
            raise
        except Exception as e:
            print(f"[YOLOv8-Face] 初始化失败: {e}")
            raise
            
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸和关键点
        
        参数:
            image: 输入图像 (BGR)
            
        返回:
            检测结果列表
        """
        if self.model is None:
            return None
            
        h, w = image.shape[:2]
        
        # 运行推理
        results = self.model(image, verbose=False, conf=self.min_confidence)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            if boxes is None or len(boxes) == 0:
                continue
                
            # 检查是否有关键点
            has_keypoints = hasattr(result, 'keypoints') and result.keypoints is not None
            
            for i, box in enumerate(boxes):
                # 获取边界框
                xyxy = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().item()
                cls_id = int(box.cls[0].cpu().item())
                
                # 检查是否是人脸类别
                # 注意：不同模型的类别ID可能不同
                # 标准YOLOv8的类别0是'person'
                # 专用人脸模型的类别0可能是'face'
                
                # 提取关键点
                landmarks = {}
                
                if has_keypoints:
                    kps = result.keypoints.data[i].cpu().numpy()
                    
                    # 假设关键点顺序: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
                    if len(kps) >= 5:
                        landmarks = {
                            'left_eye': (float(kps[0, 0]), float(kps[0, 1])),
                            'right_eye': (float(kps[1, 0]), float(kps[1, 1])),
                            'nose': (float(kps[2, 0]), float(kps[2, 1])),
                            'left_mouth': (float(kps[3, 0]), float(kps[3, 1])),
                            'right_mouth': (float(kps[4, 0]), float(kps[4, 1]))
                        }
                else:
                    # 没有关键点，从边界框估计
                    # 这是一个粗略的估计，用于没有关键点模型时
                    x1, y1, x2, y2 = xyxy
                    face_w = x2 - x1
                    face_h = y2 - y1
                    
                    # 粗略估计关键点位置
                    landmarks = {
                        'left_eye': (float(x1 + face_w * 0.35), float(y1 + face_h * 0.35)),
                        'right_eye': (float(x1 + face_w * 0.65), float(y1 + face_h * 0.35)),
                        'nose': (float(x1 + face_w * 0.5), float(y1 + face_h * 0.55)),
                        'left_mouth': (float(x1 + face_w * 0.35), float(y1 + face_h * 0.75)),
                        'right_mouth': (float(x1 + face_w * 0.65), float(y1 + face_h * 0.75))
                    }
                    
                detection = {
                    'bbox': [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                    'confidence': confidence,
                    'landmarks': landmarks,
                    'class_id': cls_id
                }
                
                detections.append(detection)
                
        # 按置信度排序，取置信度最高的人脸
        if detections:
            detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
            
        return detections if detections else None
    
    def draw_detections(self,
                        image: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果
        """
        display_frame = image.copy()
        
        for det in detections:
            bbox = det['bbox']
            conf = det['confidence']
            landmarks = det.get('landmarks', {})
            
            # 绘制边界框
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制置信度
            cv2.putText(display_frame, f"Face: {conf:.2f}",
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 绘制关键点
            if landmarks:
                # 眼睛 - 绿色
                if 'left_eye' in landmarks:
                    x, y = map(int, landmarks['left_eye'])
                    cv2.circle(display_frame, (x, y), 4, (0, 255, 0), -1)
                if 'right_eye' in landmarks:
                    x, y = map(int, landmarks['right_eye'])
                    cv2.circle(display_frame, (x, y), 4, (0, 255, 0), -1)
                    
                # 鼻子 - 黄色
                if 'nose' in landmarks:
                    x, y = map(int, landmarks['nose'])
                    cv2.circle(display_frame, (x, y), 4, (0, 255, 255), -1)
                    
                # 嘴巴 - 红色
                if 'left_mouth' in landmarks:
                    x, y = map(int, landmarks['left_mouth'])
                    cv2.circle(display_frame, (x, y), 4, (0, 0, 255), -1)
                if 'right_mouth' in landmarks:
                    x, y = map(int, landmarks['right_mouth'])
                    cv2.circle(display_frame, (x, y), 4, (0, 0, 255), -1)
                    
        return display_frame


class MTCNNDetector(BaseFaceDetector):
    """
    MTCNN人脸检测器
    提供5点关键点，稳定可靠
    """
    
    def __init__(self,
                 device: str = None,
                 min_confidence: float = 0.7,
                 min_face_size: int = 20):
        """
        初始化MTCNN检测器
        
        参数:
            device: 计算设备
            min_confidence: 最小置信度
            min_face_size: 最小人脸尺寸
        """
        super().__init__(device, min_confidence)
        self.min_face_size = min_face_size
        self.mtcnn = None
        
        self._load_model()
        
    def _load_model(self):
        """
        加载MTCNN模型
        """
        try:
            from facenet_pytorch import MTCNN
            
            print(f"[MTCNN] 初始化检测器...")
            
            self.mtcnn = MTCNN(
                keep_all=True,
                min_face_size=self.min_face_size,
                device=self.device
            )
            
            print(f"[MTCNN] 检测器初始化完成")
            
        except ImportError:
            print(f"[MTCNN] facenet-pytorch未安装")
            print(f"[MTCNN] 请运行: pip install facenet-pytorch")
            raise
        except Exception as e:
            print(f"[MTCNN] 初始化失败: {e}")
            raise
            
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸和关键点
        
        参数:
            image: 输入图像 (BGR)
            
        返回:
            检测结果列表
        """
        if self.mtcnn is None:
            return None
            
        h, w = image.shape[:2]
        
        # BGR转RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 检测
        boxes, probs, landmarks = self.mtcnn.detect(image_rgb, landmarks=True)
        
        if boxes is None or len(boxes) == 0:
            return None
            
        detections = []
        
        for i, (box, prob) in enumerate(zip(boxes, probs)):
            if prob < self.min_confidence:
                continue
                
            # 构建检测结果
            detection = {
                'bbox': [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                'confidence': float(prob),
                'landmarks': {}
            }
            
            # 添加关键点
            if landmarks is not None and i < len(landmarks):
                kps = landmarks[i]
                
                # MTCNN的5点顺序: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
                detection['landmarks'] = {
                    'left_eye': (float(kps[0, 0]), float(kps[0, 1])),
                    'right_eye': (float(kps[1, 0]), float(kps[1, 1])),
                    'nose': (float(kps[2, 0]), float(kps[2, 1])),
                    'left_mouth': (float(kps[3, 0]), float(kps[3, 1])),
                    'right_mouth': (float(kps[4, 0]), float(kps[4, 1]))
                }
                
            detections.append(detection)
            
        # 按置信度排序
        if detections:
            detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
            
        return detections if detections else None
    
    def draw_detections(self,
                        image: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果（与YOLOv8检测器相同的绘制逻辑）
        """
        display_frame = image.copy()
        
        for det in detections:
            bbox = det['bbox']
            conf = det['confidence']
            landmarks = det.get('landmarks', {})
            
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            cv2.putText(display_frame, f"Face: {conf:.2f}",
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if landmarks:
                # 眼睛 - 绿色
                for eye_key in ['left_eye', 'right_eye']:
                    if eye_key in landmarks:
                        x, y = map(int, landmarks[eye_key])
                        cv2.circle(display_frame, (x, y), 4, (0, 255, 0), -1)
                        
                # 鼻子 - 黄色
                if 'nose' in landmarks:
                    x, y = map(int, landmarks['nose'])
                    cv2.circle(display_frame, (x, y), 4, (0, 255, 255), -1)
                    
                # 嘴巴 - 红色
                for mouth_key in ['left_mouth', 'right_mouth']:
                    if mouth_key in landmarks:
                        x, y = map(int, landmarks[mouth_key])
                        cv2.circle(display_frame, (x, y), 4, (0, 0, 255), -1)
                        
        return display_frame


class UnifiedFaceDetector:
    """
    统一的人脸检测器
    自动选择可用的检测器
    """
    
    # 检测器优先级
    DETECTOR_PRIORITY = ['yolov8', 'mtcnn']
    
    def __init__(self,
                 preferred_detector: str = 'mtcnn',  # 默认使用MTCNN，更稳定
                 device: str = None,
                 **kwargs):
        """
        初始化统一检测器
        
        参数:
            preferred_detector: 首选检测器 ('yolov8' 或 'mtcnn')
            device: 计算设备
            **kwargs: 传递给检测器的额外参数
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.detector = None
        self.detector_type = None
        
        # 尝试加载首选检测器
        detectors_to_try = [preferred_detector]
        for d in self.DETECTOR_PRIORITY:
            if d not in detectors_to_try:
                detectors_to_try.append(d)
                
        for detector_type in detectors_to_try:
            try:
                if detector_type == 'yolov8':
                    print(f"[统一检测器] 尝试加载YOLOv8-Face...")
                    self.detector = YOLOv8FaceDetector(device=self.device, **kwargs)
                    self.detector_type = 'yolov8'
                    print(f"[统一检测器] 成功加载YOLOv8-Face检测器")
                    break
                elif detector_type == 'mtcnn':
                    print(f"[统一检测器] 尝试加载MTCNN...")
                    self.detector = MTCNNDetector(device=self.device, **kwargs)
                    self.detector_type = 'mtcnn'
                    print(f"[统一检测器] 成功加载MTCNN检测器")
                    break
            except Exception as e:
                print(f"[统一检测器] 加载{detector_type}失败: {e}")
                continue
                
        if self.detector is None:
            raise RuntimeError("无法加载任何检测器，请安装ultralytics或facenet-pytorch")
            
    def detect(self, image: np.ndarray) -> Optional[List[Dict]]:
        """
        检测人脸和关键点
        """
        return self.detector.detect(image)
    
    def draw_detections(self,
                        image: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        绘制检测结果
        """
        return self.detector.draw_detections(image, detections)
    
    def get_detector_type(self) -> str:
        """
        获取当前检测器类型
        """
        return self.detector_type


# 辅助函数：获取主要人脸（置信度最高的）
def get_primary_face(detections: List[Dict]) -> Optional[Dict]:
    """
    获取主要人脸（置信度最高的）
    
    参数:
        detections: 检测结果列表
        
    返回:
        置信度最高的人脸检测结果
    """
    if not detections:
        return None
        
    # 按置信度排序，返回第一个
    return sorted(detections, key=lambda x: x['confidence'], reverse=True)[0]
