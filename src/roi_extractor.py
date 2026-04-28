"""
端到端像素级检测架构 - ROI截取模块
从人脸检测结果中提取眼部、嘴部、面部图像块
这些图像块直接输入CNN-LSTM网络
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List
import torch


class ROIExtractor:
    """
    ROI截取器
    从人脸检测结果中提取眼部、嘴部、面部图像块
    """
    
    # ROI类型
    ROI_LEFT_EYE = 'left_eye'
    ROI_RIGHT_EYE = 'right_eye'
    ROI_MOUTH = 'mouth'
    ROI_FACE = 'face'
    ROI_BOTH_EYES = 'both_eyes'  # 双眼合并
    
    # 默认ROI尺寸
    DEFAULT_EYE_SIZE = (64, 64)
    DEFAULT_MOUTH_SIZE = (96, 64)
    DEFAULT_FACE_SIZE = (128, 128)
    DEFAULT_BOTH_EYES_SIZE = (128, 64)
    
    def __init__(self,
                 eye_size: Tuple[int, int] = None,
                 mouth_size: Tuple[int, int] = None,
                 face_size: Tuple[int, int] = None,
                 both_eyes_size: Tuple[int, int] = None,
                 eye_scale: float = 2.5,
                 mouth_scale: float = 2.0,
                 grayscale: bool = True,
                 normalize: bool = True,
                 mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                 std: Tuple[float, float, float] = (0.229, 0.224, 0.225)):
        """
        初始化ROI截取器
        
        参数:
            eye_size: 眼睛ROI尺寸 (height, width)
            mouth_size: 嘴部ROI尺寸
            face_size: 面部ROI尺寸
            both_eyes_size: 双眼合并ROI尺寸
            eye_scale: 眼睛区域扩展比例（相对于两眼间距）
            mouth_scale: 嘴部区域扩展比例
            grayscale: 是否转换为灰度图
            normalize: 是否归一化
            mean: 归一化均值（RGB顺序）
            std: 归一化标准差
        """
        self.eye_size = eye_size or self.DEFAULT_EYE_SIZE
        self.mouth_size = mouth_size or self.DEFAULT_MOUTH_SIZE
        self.face_size = face_size or self.DEFAULT_FACE_SIZE
        self.both_eyes_size = both_eyes_size or self.DEFAULT_BOTH_EYES_SIZE
        
        self.eye_scale = eye_scale
        self.mouth_scale = mouth_scale
        
        self.grayscale = grayscale
        self.normalize = normalize
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        
        # 验证尺寸
        self._validate_sizes()
        
        print(f"[ROI截取器] 初始化完成")
        print(f"  眼睛ROI尺寸: {self.eye_size}")
        print(f"  嘴部ROI尺寸: {self.mouth_size}")
        print(f"  面部ROI尺寸: {self.face_size}")
        print(f"  灰度图: {self.grayscale}")
        print(f"  归一化: {self.normalize}")
        
    def _validate_sizes(self):
        """
        验证ROI尺寸
        """
        for size_name, size in [('eye', self.eye_size),
                                 ('mouth', self.mouth_size),
                                 ('face', self.face_size),
                                 ('both_eyes', self.both_eyes_size)]:
            if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
                raise ValueError(f"无效的{size_name}尺寸: {size}")
                
    def extract_all(self,
                    image: np.ndarray,
                    detection: Dict,
                    roi_types: List[str] = None) -> Dict[str, np.ndarray]:
        """
        提取所有指定类型的ROI
        
        参数:
            image: 原始图像 (BGR格式, HWC)
            detection: 人脸检测结果（包含bbox和landmarks）
            roi_types: 要提取的ROI类型列表，默认为所有类型
            
        返回:
            ROI字典，键为ROI类型，值为图像数组
        """
        if roi_types is None:
            roi_types = [self.ROI_LEFT_EYE, self.ROI_RIGHT_EYE, 
                        self.ROI_MOUTH, self.ROI_FACE]
                        
        rois = {}
        
        for roi_type in roi_types:
            roi = self.extract_roi(image, detection, roi_type)
            if roi is not None:
                rois[roi_type] = roi
                
        return rois
    
    def extract_roi(self,
                    image: np.ndarray,
                    detection: Dict,
                    roi_type: str) -> Optional[np.ndarray]:
        """
        提取单个ROI
        
        参数:
            image: 原始图像
            detection: 人脸检测结果
            roi_type: ROI类型
            
        返回:
            ROI图像或None
        """
        landmarks = detection.get('landmarks', {})
        bbox = detection.get('bbox', [0, 0, image.shape[1], image.shape[0]])
        
        if roi_type == self.ROI_LEFT_EYE:
            return self._extract_eye_roi(image, landmarks, 'left')
        elif roi_type == self.ROI_RIGHT_EYE:
            return self._extract_eye_roi(image, landmarks, 'right')
        elif roi_type == self.ROI_MOUTH:
            return self._extract_mouth_roi(image, landmarks)
        elif roi_type == self.ROI_FACE:
            return self._extract_face_roi(image, bbox)
        elif roi_type == self.ROI_BOTH_EYES:
            return self._extract_both_eyes_roi(image, landmarks)
        else:
            print(f"警告: 未知的ROI类型: {roi_type}")
            return None
            
    def _extract_eye_roi(self,
                         image: np.ndarray,
                         landmarks: Dict,
                         eye_side: str) -> Optional[np.ndarray]:
        """
        提取眼睛ROI
        
        参数:
            image: 原始图像
            landmarks: 关键点字典
            eye_side: 'left' 或 'right'
            
        返回:
            眼睛ROI图像
        """
        eye_key = f'{eye_side}_eye'
        
        if eye_key not in landmarks:
            return None
            
        eye_center = np.array(landmarks[eye_key], dtype=np.float32)
        
        # 计算两眼间距用于确定尺寸
        left_eye = landmarks.get('left_eye')
        right_eye = landmarks.get('right_eye')
        
        if left_eye is not None and right_eye is not None:
            eye_distance = np.linalg.norm(
                np.array(left_eye) - np.array(right_eye)
            )
            roi_half_size = int(eye_distance * self.eye_scale / 2)
        else:
            # 默认使用图像的1/8
            h, w = image.shape[:2]
            roi_half_size = min(h, w) // 16
            
        # 计算边界框
        x1 = int(eye_center[0] - roi_half_size)
        y1 = int(eye_center[1] - roi_half_size)
        x2 = int(eye_center[0] + roi_half_size)
        y2 = int(eye_center[1] + roi_half_size)
        
        # 提取ROI
        roi = self._safe_crop(image, x1, y1, x2, y2)
        
        # 调整尺寸
        roi = cv2.resize(roi, (self.eye_size[1], self.eye_size[0]))
        
        # 预处理
        roi = self._preprocess_roi(roi)
        
        return roi
    
    def _extract_mouth_roi(self,
                           image: np.ndarray,
                           landmarks: Dict) -> Optional[np.ndarray]:
        """
        提取嘴部ROI
        
        参数:
            image: 原始图像
            landmarks: 关键点字典
            
        返回:
            嘴部ROI图像
        """
        left_mouth = landmarks.get('left_mouth')
        right_mouth = landmarks.get('right_mouth')
        
        if left_mouth is None or right_mouth is None:
            return None
            
        left_mouth = np.array(left_mouth, dtype=np.float32)
        right_mouth = np.array(right_mouth, dtype=np.float32)
        
        # 计算嘴部中心
        mouth_center = (left_mouth + right_mouth) / 2
        
        # 计算嘴部宽度
        mouth_width = np.linalg.norm(right_mouth - left_mouth)
        
        # 计算边界框
        # 宽度基于嘴宽，高度基于宽度的比例
        roi_width = int(mouth_width * self.mouth_scale)
        roi_height = int(roi_width * (self.mouth_size[0] / self.mouth_size[1]))
        
        x1 = int(mouth_center[0] - roi_width // 2)
        y1 = int(mouth_center[1] - roi_height // 2)
        x2 = x1 + roi_width
        y2 = y1 + roi_height
        
        # 提取ROI
        roi = self._safe_crop(image, x1, y1, x2, y2)
        
        # 调整尺寸
        roi = cv2.resize(roi, (self.mouth_size[1], self.mouth_size[0]))
        
        # 预处理
        roi = self._preprocess_roi(roi)
        
        return roi
    
    def _extract_face_roi(self,
                          image: np.ndarray,
                          bbox: List[float]) -> Optional[np.ndarray]:
        """
        提取面部ROI
        
        参数:
            image: 原始图像
            bbox: 人脸边界框 [x1, y1, x2, y2]
            
        返回:
            面部ROI图像
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # 稍微扩展边界框
        h, w = image.shape[:2]
        expansion = int(min(x2 - x1, y2 - y1) * 0.1)
        
        x1 = max(0, x1 - expansion)
        y1 = max(0, y1 - expansion)
        x2 = min(w, x2 + expansion)
        y2 = min(h, y2 + expansion)
        
        # 提取ROI
        roi = self._safe_crop(image, x1, y1, x2, y2)
        
        # 调整尺寸
        roi = cv2.resize(roi, (self.face_size[1], self.face_size[0]))
        
        # 预处理
        roi = self._preprocess_roi(roi)
        
        return roi
    
    def _extract_both_eyes_roi(self,
                               image: np.ndarray,
                               landmarks: Dict) -> Optional[np.ndarray]:
        """
        提取双眼合并ROI
        
        参数:
            image: 原始图像
            landmarks: 关键点字典
            
        返回:
            双眼合并ROI图像
        """
        left_eye = landmarks.get('left_eye')
        right_eye = landmarks.get('right_eye')
        
        if left_eye is None or right_eye is None:
            return None
            
        left_eye = np.array(left_eye, dtype=np.float32)
        right_eye = np.array(right_eye, dtype=np.float32)
        
        # 计算中心和尺寸
        eye_distance = np.linalg.norm(right_eye - left_eye)
        center = (left_eye + right_eye) / 2
        
        # 边界框（宽度基于眼距，高度基于宽度的比例）
        roi_width = int(eye_distance * 2.0)
        roi_height = int(roi_width * (self.both_eyes_size[0] / self.both_eyes_size[1]))
        
        x1 = int(center[0] - roi_width // 2)
        y1 = int(center[1] - roi_height // 2)
        x2 = x1 + roi_width
        y2 = y1 + roi_height
        
        # 提取ROI
        roi = self._safe_crop(image, x1, y1, x2, y2)
        
        # 调整尺寸
        roi = cv2.resize(roi, (self.both_eyes_size[1], self.both_eyes_size[0]))
        
        # 预处理
        roi = self._preprocess_roi(roi)
        
        return roi
    
    def _safe_crop(self,
                   image: np.ndarray,
                   x1: int, y1: int,
                   x2: int, y2: int) -> np.ndarray:
        """
        安全裁剪（处理边界情况）
        
        参数:
            image: 原始图像
            x1, y1, x2, y2: 边界框坐标
            
        返回:
            裁剪后的图像
        """
        h, w = image.shape[:2]
        
        # 限制在图像范围内
        x1_clamped = max(0, x1)
        y1_clamped = max(0, y1)
        x2_clamped = min(w, x2)
        y2_clamped = min(h, y2)
        
        # 裁剪
        roi = image[y1_clamped:y2_clamped, x1_clamped:x2_clamped]
        
        # 如果有边界，进行填充
        pad_left = max(0, -x1)
        pad_right = max(0, x2 - w)
        pad_top = max(0, -y1)
        pad_bottom = max(0, y2 - h)
        
        if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
            # 使用边缘复制填充
            roi = cv2.copyMakeBorder(
                roi,
                pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_REPLICATE
            )
            
        return roi
    
    def _preprocess_roi(self, roi: np.ndarray) -> np.ndarray:
        """
        预处理ROI
        
        参数:
            roi: 原始ROI图像 (BGR, HWC, uint8)
            
        返回:
            预处理后的ROI
            - 如果grayscale=True: (H, W) float32
            - 如果grayscale=False: (H, W, C) float32, RGB顺序
        """
        # 转换为float32
        roi = roi.astype(np.float32)
        
        # 灰度转换
        if self.grayscale:
            if len(roi.shape) == 3:
                # BGR转灰度
                roi = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2GRAY)
                roi = roi.astype(np.float32)
            # 添加通道维度
            roi = np.expand_dims(roi, axis=-1)
        else:
            # BGR转RGB
            roi = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2RGB)
            roi = roi.astype(np.float32)
            
        # 归一化到 [0, 1]
        roi = roi / 255.0
        
        # 标准化（使用ImageNet统计量或自定义）
        if self.normalize:
            if self.grayscale:
                # 灰度图：使用均值
                mean = np.mean(self.mean)
                std = np.mean(self.std)
                roi = (roi - mean) / std
            else:
                # RGB图：逐通道
                roi = (roi - self.mean) / self.std
                
        return roi
    
    def preprocess_roi_for_inference(self, roi: np.ndarray) -> torch.Tensor:
        """
        将ROI预处理为模型输入格式
        
        参数:
            roi: 预处理后的ROI numpy数组
            
        返回:
            PyTorch张量 (batch_size=1, channels, height, width)
        """
        # HWC -> CHW
        if len(roi.shape) == 3:
            tensor = torch.from_numpy(roi).permute(2, 0, 1).float()
        else:
            tensor = torch.from_numpy(roi).float()
            
        # 添加batch维度
        tensor = tensor.unsqueeze(0)
        
        return tensor
    
    def extract_and_preprocess(self,
                                image: np.ndarray,
                                detection: Dict,
                                roi_types: List[str] = None) -> Dict[str, torch.Tensor]:
        """
        提取ROI并预处理为张量
        
        参数:
            image: 原始图像
            detection: 检测结果
            roi_types: ROI类型列表
            
        返回:
            ROI张量字典
        """
        rois = self.extract_all(image, detection, roi_types)
        
        tensors = {}
        for roi_type, roi in rois.items():
            tensors[roi_type] = self.preprocess_roi_for_inference(roi)
            
        return tensors


class MultiROIFeatureExtractor:
    """
    多ROI特征提取器
    整合多个ROI的特征
    """
    
    def __init__(self,
                 roi_extractor: ROIExtractor = None,
                 roi_types: List[str] = None):
        """
        初始化多ROI特征提取器
        
        参数:
            roi_extractor: ROI截取器
            roi_types: 要提取的ROI类型
        """
        self.roi_extractor = roi_extractor or ROIExtractor()
        self.roi_types = roi_types or [
            ROIExtractor.ROI_LEFT_EYE,
            ROIExtractor.ROI_RIGHT_EYE,
            ROIExtractor.ROI_MOUTH
        ]
        
    def extract_batch(self,
                      images: List[np.ndarray],
                      detections: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        批量提取ROI
        
        参数:
            images: 图像列表
            detections: 检测结果列表
            
        返回:
            按ROI类型分组的张量字典 (batch_size, channels, height, width)
        """
        batch_rois = {roi_type: [] for roi_type in self.roi_types}
        
        for image, detection in zip(images, detections):
            if detection is None:
                # 如果没有检测到人脸，使用零填充
                for roi_type in self.roi_types:
                    size = self._get_roi_size(roi_type)
                    channels = 1 if self.roi_extractor.grayscale else 3
                    zero_roi = torch.zeros(
                        1, channels, size[0], size[1],
                        dtype=torch.float32
                    )
                    batch_rois[roi_type].append(zero_roi)
                continue
                
            # 提取ROI
            rois = self.roi_extractor.extract_and_preprocess(
                image, detection, self.roi_types
            )
            
            for roi_type in self.roi_types:
                if roi_type in rois:
                    batch_rois[roi_type].append(rois[roi_type])
                else:
                    # 缺失的ROI用零填充
                    size = self._get_roi_size(roi_type)
                    channels = 1 if self.roi_extractor.grayscale else 3
                    zero_roi = torch.zeros(
                        1, channels, size[0], size[1],
                        dtype=torch.float32
                    )
                    batch_rois[roi_type].append(zero_roi)
                    
        # 拼接batch
        result = {}
        for roi_type, roi_list in batch_rois.items():
            if roi_list:
                result[roi_type] = torch.cat(roi_list, dim=0)
                
        return result
    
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
        elif roi_type == ROIExtractor.ROI_BOTH_EYES:
            return self.roi_extractor.both_eyes_size
        else:
            return (64, 64)


# 辅助函数：可视化ROI
def visualize_rois(image: np.ndarray,
                   rois: Dict[str, np.ndarray],
                   detection: Dict = None,
                   grayscale: bool = True) -> np.ndarray:
    """
    可视化ROI（用于调试）
    
    参数:
        image: 原始图像
        rois: ROI字典
        detection: 检测结果（可选）
        grayscale: ROI是否为灰度图
        
    返回:
        可视化图像
    """
    display = image.copy()
    
    # 绘制检测框
    if detection:
        bbox = detection.get('bbox')
        if bbox:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        landmarks = detection.get('landmarks', {})
        for name, point in landmarks.items():
            x, y = map(int, point)
            cv2.circle(display, (x, y), 4, (0, 255, 0), -1)
            
    # 在右侧拼接ROI
    h, w = display.shape[:2]
    
    # 计算拼接画布大小
    roi_h = max([roi.shape[0] for roi in rois.values()]) if rois else 64
    total_roi_w = sum([roi.shape[1] for roi in rois.values()]) if rois else 0
    
    canvas_h = max(h, roi_h)
    canvas_w = w + total_roi_w + 20  # 20像素间隔
    
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    
    # 放置原始图像
    canvas[:h, :w] = display
    
    # 放置ROI
    current_x = w + 10
    
    for roi_type, roi in rois.items():
        # 反归一化用于显示
        roi_display = roi.copy()
        
        # 假设是[0,1]或标准化后的值
        roi_display = np.clip(roi_display, 0, 1)
        roi_display = (roi_display * 255).astype(np.uint8)
        
        if grayscale and len(roi_display.shape) == 3:
            roi_display = roi_display[:, :, 0]  # 取第一个通道
            
        if len(roi_display.shape) == 2:
            roi_display = cv2.cvtColor(roi_display, cv2.COLOR_GRAY2BGR)
            
        roi_h, roi_w = roi_display.shape[:2]
        
        # 居中放置
        y_offset = (canvas_h - roi_h) // 2
        canvas[y_offset:y_offset + roi_h, current_x:current_x + roi_w] = roi_display
        
        # 添加标签
        cv2.putText(canvas, roi_type,
                   (current_x, y_offset - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                   
        current_x += roi_w + 5
        
    return canvas
