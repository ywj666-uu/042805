"""
光流辅助的墨镜穿透检测模块
应对长春午后强光和墨镜下的眼部特征检测难题
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum
from collections import deque
import time


class SunglassStatus(Enum):
    """
    墨镜状态枚举
    """
    UNKNOWN = 'unknown'
    NO_SUNGLASSES = 'no_sunglasses'    # 未佩戴墨镜
    DARK_SUNGLASSES = 'dark_sunglasses'  # 深色墨镜（看不到眼睛）
    TRANSPARENT = 'transparent'         # 透明/浅色墨镜


class EyeStatus(Enum):
    """
    眼睛状态枚举
    """
    UNKNOWN = 'unknown'
    OPEN = 'open'
    CLOSED = 'closed'
    PARTIALLY_OPEN = 'partially_open'


@dataclass
class OpticalFlowFeatures:
    """
    光流特征
    """
    flow_magnitude: float = 0.0         # 平均光流大小
    flow_direction: float = 0.0          # 光流方向
    vertical_flow: float = 0.0           # 垂直光流分量（眼睑运动主要是垂直的）
    horizontal_flow: float = 0.0         # 水平光流分量
    motion_intensity: float = 0.0        # 运动强度
    blink_likelihood: float = 0.0        # 眨眼可能性
    valid_points: int = 0                 # 有效光流点数


@dataclass
class EyeEnhancementResult:
    """
    眼睛增强结果
    """
    original_roi: np.ndarray
    enhanced_roi: np.ndarray
    contrast_enhanced: np.ndarray
    edge_enhanced: np.ndarray
    
    # 质量评分
    original_quality: float = 0.0
    enhanced_quality: float = 0.0
    
    # 墨镜检测
    sunglass_status: SunglassStatus = SunglassStatus.UNKNOWN
    sunglass_confidence: float = 0.0
    
    # 眼睛状态
    eye_status: EyeStatus = EyeStatus.UNKNOWN
    eye_openness: float = 0.5  # 0.0-1.0，1.0完全睁开


class SunglassDetector:
    """
    墨镜检测器
    通过颜色、亮度、边缘信息检测是否佩戴墨镜
    """
    
    def __init__(self,
                 brightness_threshold: float = 80.0,
                 contrast_threshold: float = 30.0):
        """
        初始化墨镜检测器
        
        参数:
            brightness_threshold: 亮度阈值（低于此值认为是深色）
            contrast_threshold: 对比度阈值（低于此值认为看不到细节）
        """
        self.brightness_threshold = brightness_threshold
        self.contrast_threshold = contrast_threshold
        
    def detect(self, eye_roi: np.ndarray) -> Tuple[SunglassStatus, float]:
        """
        检测是否佩戴墨镜
        
        参数:
            eye_roi: 眼睛ROI图像
            
        返回:
            (墨镜状态, 置信度)
        """
        if eye_roi is None or eye_roi.size == 0:
            return SunglassStatus.UNKNOWN, 0.0
            
        # 转换为灰度
        if len(eye_roi.shape) == 3:
            gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_roi.copy()
            
        h, w = gray.shape
        
        # 1. 亮度分析
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        # 2. 对比度分析（标准差）
        contrast = std_brightness
        
        # 3. 边缘检测（看是否有眼睛细节）
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        
        # 4. 颜色分析（如果是彩色图像）
        color_hint = 0.0
        if len(eye_roi.shape) == 3:
            # 墨镜通常是灰色或深色，彩色饱和度低
            hsv = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2HSV)
            saturation = np.mean(hsv[:, :, 1])
            if saturation < 30:
                color_hint = 0.3  # 低饱和度，可能是墨镜
                
        # 综合判断
        dark_score = 0.0
        
        # 亮度很低
        if mean_brightness < self.brightness_threshold:
            dark_score += 0.4
            
        # 对比度很低（看不到细节）
        if contrast < self.contrast_threshold:
            dark_score += 0.4
            
        # 边缘很少
        if edge_density < 0.05:
            dark_score += 0.2
            
        # 颜色提示
        dark_score += color_hint
        
        # 置信度计算
        confidence = min(dark_score, 1.0)
        
        if dark_score > 0.7:
            status = SunglassStatus.DARK_SUNGLASSES
        elif dark_score > 0.3:
            status = SunglassStatus.TRANSPARENT
        else:
            status = SunglassStatus.NO_SUNGLASSES
            
        return status, confidence
    
    def is_eye_visible(self, eye_roi: np.ndarray) -> bool:
        """
        判断眼睛是否可见（未被墨镜完全遮挡）
        
        参数:
            eye_roi: 眼睛ROI
            
        返回:
            是否可见
        """
        status, _ = self.detect(eye_roi)
        return status in [SunglassStatus.NO_SUNGLASSES, SunglassStatus.TRANSPARENT]


class EyeImageEnhancer:
    """
    眼睛图像增强器
    使用多种技术增强眼睛ROI，提高在强光和墨镜下的可见性
    """
    
    def __init__(self,
                 clahe_clip_limit: float = 3.0,
                 clahe_grid_size: int = 8):
        """
        初始化图像增强器
        
        参数:
            clahe_clip_limit: CLAHE对比度限制
            clahe_grid_size: CLAHE网格大小
        """
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit,
            tileGridSize=(clahe_grid_size, clahe_grid_size)
        )
        
    def enhance(self, eye_roi: np.ndarray) -> EyeEnhancementResult:
        """
        增强眼睛ROI图像
        
        参数:
            eye_roi: 输入眼睛ROI
            
        返回:
            增强结果
        """
        if eye_roi is None or eye_roi.size == 0:
            return EyeEnhancementResult(
                original_roi=np.array([]),
                enhanced_roi=np.array([]),
                contrast_enhanced=np.array([]),
                edge_enhanced=np.array([])
            )
            
        # 转换为灰度
        if len(eye_roi.shape) == 3:
            gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_roi.copy()
            
        original_quality = self._calculate_quality(gray)
        
        # 1. CLAHE对比度增强
        contrast_enhanced = self.clahe.apply(gray)
        
        # 2. 自适应直方图均衡化
        # clahe已经做了，这里再做边缘增强
        
        # 3. 边缘增强（Laplacian）
        laplacian = cv2.Laplacian(contrast_enhanced, cv2.CV_64F)
        laplacian = cv2.convertScaleAbs(laplacian)
        edge_enhanced = cv2.addWeighted(contrast_enhanced, 0.8, laplacian, 0.2, 0)
        
        # 4. 多尺度增强（结合不同分辨率）
        enhanced = self._multi_scale_enhance(gray)
        
        # 计算增强后的质量
        enhanced_quality = self._calculate_quality(enhanced)
        
        # 检测墨镜
        sunglass_detector = SunglassDetector()
        sunglass_status, sunglass_confidence = sunglass_detector.detect(eye_roi)
        
        # 估计眼睛睁开程度
        eye_openness = self._estimate_eye_openness(enhanced, sunglass_status)
        eye_status = self._get_eye_status(eye_openness)
        
        return EyeEnhancementResult(
            original_roi=gray,
            enhanced_roi=enhanced,
            contrast_enhanced=contrast_enhanced,
            edge_enhanced=edge_enhanced,
            original_quality=original_quality,
            enhanced_quality=enhanced_quality,
            sunglass_status=sunglass_status,
            sunglass_confidence=sunglass_confidence,
            eye_status=eye_status,
            eye_openness=eye_openness
        )
        
    def _multi_scale_enhance(self, gray: np.ndarray) -> np.ndarray:
        """
        多尺度增强
        """
        # 构建高斯金字塔
        pyramid = [gray.astype(np.float32)]
        for i in range(2):
            down = cv2.pyrDown(pyramid[-1])
            pyramid.append(down)
            
        # 对每一层进行增强
        enhanced_pyramid = []
        for level, img in enumerate(pyramid):
            # CLAHE增强
            img_uint8 = cv2.convertScaleAbs(img)
            enhanced = self.clahe.apply(img_uint8)
            enhanced_pyramid.append(enhanced.astype(np.float32))
            
        # 重建
        result = enhanced_pyramid[-1]
        for i in range(len(enhanced_pyramid) - 2, -1, -1):
            result = cv2.pyrUp(result)
            # 调整大小（可能有1像素差异）
            result = cv2.resize(result, (enhanced_pyramid[i].shape[1], enhanced_pyramid[i].shape[0]))
            result = cv2.addWeighted(result, 0.5, enhanced_pyramid[i], 0.5, 0)
            
        return cv2.convertScaleAbs(result)
    
    def _calculate_quality(self, gray: np.ndarray) -> float:
        """
        计算图像质量评分
        基于对比度、清晰度等
        """
        if gray.size == 0:
            return 0.0
            
        # 1. 对比度（标准差）
        contrast = np.std(gray)
        
        # 2. 清晰度（梯度）
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        sharpness = np.mean(gradient_magnitude)
        
        # 3. 综合评分
        quality_score = (
            min(contrast / 50.0, 1.0) * 0.5 +
            min(sharpness / 100.0, 1.0) * 0.5
        )
        
        return quality_score
    
    def _estimate_eye_openness(self,
                                enhanced_gray: np.ndarray,
                                sunglass_status: SunglassStatus) -> float:
        """
        估计眼睛睁开程度
        
        参数:
            enhanced_gray: 增强后的灰度图
            sunglass_status: 墨镜状态
            
        返回:
            睁开程度 (0.0-1.0)
        """
        if enhanced_gray.size == 0:
            return 0.5
            
        h, w = enhanced_gray.shape
        
        # 如果是深色墨镜，无法直接判断
        if sunglass_status == SunglassStatus.DARK_SUNGLASSES:
            return 0.5  # 不确定，需要光流辅助
            
        try:
            # 方法1: 基于水平投影分析眼睑
            # 水平方向取中间三分之一
            middle_region = enhanced_gray[:, w//4 : 3*w//4]
            
            # 垂直投影（按行求和）
            vertical_projection = np.mean(middle_region, axis=1)
            
            # 寻找亮暗交界（可能是眼睑位置）
            # 归一化
            proj_normalized = (vertical_projection - vertical_projection.min()) / \
                            (vertical_projection.max() - vertical_projection.min() + 1e-6)
                            
            # 计算"开口程度"
            # 高值区域占比
            open_ratio = np.sum(proj_normalized > 0.5) / len(proj_normalized)
            
            # 方法2: 边缘检测看是否有瞳孔/虹膜
            edges = cv2.Canny(enhanced_gray, 30, 100)
            
            # 寻找圆形（瞳孔）
            circles = cv2.HoughCircles(
                enhanced_gray,
                cv2.HOUGH_GRADIENT,
                dp=1,
                minDist=h//2,
                param1=50,
                param2=20,
                minRadius=h//8,
                maxRadius=h//3
            )
            
            has_pupil = circles is not None
            
            # 综合判断
            if has_pupil:
                # 检测到瞳孔，很可能是睁开的
                base_openness = 0.7
            else:
                base_openness = 0.3 + open_ratio * 0.4
                
            # 结合边缘密度
            edge_density = np.sum(edges > 0) / (h * w)
            edge_factor = min(edge_density * 10, 1.0)
            
            # 更多边缘通常意味着睁开（有睫毛、瞳孔等）
            final_openness = base_openness * 0.7 + edge_factor * 0.3
            
            return np.clip(final_openness, 0.0, 1.0)
            
        except Exception:
            return 0.5
    
    def _get_eye_status(self, openness: float) -> EyeStatus:
        """
        根据睁开程度获取眼睛状态
        """
        if openness > 0.7:
            return EyeStatus.OPEN
        elif openness > 0.4:
            return EyeStatus.PARTIALLY_OPEN
        else:
            return EyeStatus.CLOSED


class OpticalFlowTracker:
    """
    光流跟踪器
    通过跟踪眼睑运动判断眼睛状态，即使戴着墨镜
    """
    
    def __init__(self,
                 feature_params: Dict = None,
                 lk_params: Dict = None):
        """
        初始化光流跟踪器
        
        参数:
            feature_params: Shi-Tomasi角点检测参数
            lk_params: Lucas-Kanade光流参数
        """
        # 默认特征点检测参数
        self.feature_params = feature_params or {
            'maxCorners': 30,
            'qualityLevel': 0.1,
            'minDistance': 5,
            'blockSize': 7
        }
        
        # 默认光流参数
        self.lk_params = lk_params or {
            'winSize': (15, 15),
            'maxLevel': 2,
            'criteria': (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        }
        
        # 上一帧的状态
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_points: Optional[np.ndarray] = None
        
        # 光流历史
        self._flow_history: deque = deque(maxlen=10)
        
        # 眨眼检测
        self._blink_buffer: deque = deque(maxlen=15)  # 约0.5秒（30fps）
        
    def track(self,
              current_gray: np.ndarray,
              eye_roi: np.ndarray = None) -> OpticalFlowFeatures:
        """
        跟踪光流
        
        参数:
            current_gray: 当前灰度帧
            eye_roi: 眼睛ROI（可选，用于在ROI内跟踪）
            
        返回:
            光流特征
        """
        features = OpticalFlowFeatures()
        
        if current_gray is None or current_gray.size == 0:
            return features
            
        # 如果是第一帧，初始化
        if self._prev_gray is None:
            self._prev_gray = current_gray.copy()
            
            # 检测特征点
            if eye_roi is not None and eye_roi.size > 0:
                # 使用ROI区域
                mask = np.zeros_like(current_gray)
                # 这里需要知道ROI在原图中的位置
                # 简化：直接在整张图检测
            self._prev_points = cv2.goodFeaturesToTrack(
                current_gray,
                mask=None,
                **self.feature_params
            )
            return features
            
        # 计算光流
        if self._prev_points is not None and len(self._prev_points) > 0:
            current_points, status, err = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                current_gray,
                self._prev_points,
                None,
                **self.lk_params
            )
            
            # 筛选有效点
            if current_points is not None:
                good_new = current_points[status == 1]
                good_old = self._prev_points[status == 1]
                
                features.valid_points = len(good_new)
                
                if len(good_new) > 0:
                    # 计算光流
                    flow_vectors = good_new - good_old
                    
                    # 平均光流大小
                    flow_magnitudes = np.sqrt(
                        flow_vectors[:, 0]**2 + flow_vectors[:, 1]**2
                    )
                    features.flow_magnitude = float(np.mean(flow_magnitudes))
                    
                    # 垂直和水平分量
                    features.vertical_flow = float(np.mean(np.abs(flow_vectors[:, 1])))
                    features.horizontal_flow = float(np.mean(np.abs(flow_vectors[:, 0])))
                    
                    # 运动强度
                    features.motion_intensity = float(np.sum(flow_magnitudes) / max(len(flow_magnitudes), 1))
                    
                    # 检测眨眼模式（短暂的垂直运动，然后恢复）
                    # 眨眼时眼睑快速闭合然后张开
                    features.blink_likelihood = self._detect_blink_pattern(
                        features.vertical_flow,
                        features.horizontal_flow
                    )
                    
                    # 更新历史
                    self._flow_history.append({
                        'time': time.time(),
                        'vertical': features.vertical_flow,
                        'magnitude': features.flow_magnitude
                    })
                    
                # 更新特征点（定期重新检测）
                if len(good_new) < 10 or np.random.random() < 0.05:
                    new_points = cv2.goodFeaturesToTrack(
                        current_gray,
                        mask=None,
                        **self.feature_params
                    )
                    if new_points is not None:
                        if len(good_new) > 0:
                            self._prev_points = np.concatenate(
                                [good_new.reshape(-1, 1, 2), new_points],
                                axis=0
                            )
                        else:
                            self._prev_points = new_points
                    else:
                        self._prev_points = good_new.reshape(-1, 1, 2)
                else:
                    self._prev_points = good_new.reshape(-1, 1, 2)
                    
        # 更新上一帧
        self._prev_gray = current_gray.copy()
        
        return features
    
    def _detect_blink_pattern(self,
                                vertical_flow: float,
                                horizontal_flow: float) -> float:
        """
        检测眨眼模式
        
        眨眼特征：
        1. 主要是垂直运动（眼睑上下）
        2. 运动是短暂的（约100-200ms）
        3. 垂直运动远大于水平运动
        """
        # 1. 垂直/水平比例
        if horizontal_flow > 0.1:
            vertical_ratio = vertical_flow / (horizontal_flow + 1e-6)
        else:
            vertical_ratio = 10.0  # 水平运动很小，认为是垂直主导
            
        # 2. 运动幅度是否在眨眼范围内
        # 眨眼时的运动幅度通常在0.5-5.0像素之间（取决于分辨率）
        magnitude_score = 0.0
        if 0.3 < vertical_flow < 10.0:
            magnitude_score = 1.0
        elif 0.1 < vertical_flow < 20.0:
            magnitude_score = 0.5
            
        # 3. 垂直主导得分
        vertical_score = 0.0
        if vertical_ratio > 3.0:
            vertical_score = 1.0
        elif vertical_ratio > 1.5:
            vertical_score = 0.5
            
        # 4. 时间模式检测
        # 检查历史，看是否有"运动-静止"的模式
        time_score = self._check_temporal_pattern(vertical_flow)
        
        # 综合得分
        blink_likelihood = (
            magnitude_score * 0.3 +
            vertical_score * 0.4 +
            time_score * 0.3
        )
        
        # 添加到缓冲区
        self._blink_buffer.append(blink_likelihood)
        
        return blink_likelihood
    
    def _check_temporal_pattern(self, current_vertical: float) -> float:
        """
        检查时间模式
        眨眼通常是：静止 -> 运动（闭合）-> 运动（张开）-> 静止
        """
        if len(self._blink_buffer) < 5:
            return 0.3  # 数据不足，返回中性值
            
        # 获取最近的历史
        recent = list(self._blink_buffer)[-5:]
        recent_vertical = [h.get('vertical', 0) if isinstance(h, dict) else 0 
                           for h in self._flow_history][-5:] if self._flow_history else [0]
        
        # 检查是否有运动峰值
        if len(recent_vertical) >= 3:
            # 当前是否是峰值
            middle = recent_vertical[1] if len(recent_vertical) > 1 else 0
            if current_vertical > 0.5 and current_vertical > middle:
                return 0.6
                
        return 0.3
    
    def detect_blink_event(self) -> bool:
        """
        检测是否发生了眨眼事件
        
        返回:
            是否检测到眨眼
        """
        if len(self._blink_buffer) < 8:
            return False
            
        # 查找最近的高可能性点
        recent = list(self._blink_buffer)[-8:]
        
        # 检查是否有"上升-峰值-下降"的模式
        has_peak = False
        peak_idx = -1
        
        for i in range(1, len(recent) - 1):
            if recent[i] > 0.5 and recent[i] > recent[i-1] and recent[i] > recent[i+1]:
                has_peak = True
                peak_idx = i
                break
                
        if has_peak and peak_idx >= 2 and peak_idx <= len(recent) - 3:
            # 确认峰值前后有上升和下降
            rising = recent[peak_idx] > recent[peak_idx-1] > recent[peak_idx-2]
            falling = recent[peak_idx] > recent[peak_idx+1] > recent[peak_idx+2]
            
            if rising or falling:
                return True
                
        return False
    
    def reset(self):
        """
        重置状态
        """
        self._prev_gray = None
        self._prev_points = None
        self._flow_history.clear()
        self._blink_buffer.clear()


class SunglassPenetrationDetector:
    """
    墨镜穿透检测器（综合版）
    结合图像增强和光流分析，在墨镜下也能判断眼睛状态
    """
    
    # 状态置信度阈值
    CONFIDENCE_HIGH = 0.7
    CONFIDENCE_MEDIUM = 0.4
    
    def __init__(self,
                 use_optical_flow: bool = True,
                 use_enhancement: bool = True):
        """
        初始化墨镜穿透检测器
        
        参数:
            use_optical_flow: 是否使用光流分析
            use_enhancement: 是否使用图像增强
        """
        self.use_optical_flow = use_optical_flow
        self.use_enhancement = use_enhancement
        
        # 子模块
        self.sunglass_detector = SunglassDetector()
        self.enhancer = EyeImageEnhancer()
        self.flow_tracker = OpticalFlowTracker()
        
        # 历史状态
        self._status_history: deque = deque(maxlen=30)
        self._openness_history: deque = deque(maxlen=30)
        
        # 眨眼计数
        self.blink_count = 0
        self._last_blink_time = 0.0
        
    def process(self,
                eye_roi: np.ndarray,
                full_frame_gray: np.ndarray = None) -> Dict:
        """
        处理单帧
        
        参数:
            eye_roi: 眼睛ROI图像
            full_frame_gray: 完整帧的灰度图（用于光流）
            
        返回:
            处理结果字典
        """
        result = {
            'sunglass_status': SunglassStatus.UNKNOWN,
            'sunglass_confidence': 0.0,
            'eye_status': EyeStatus.UNKNOWN,
            'eye_openness': 0.5,
            'blink_detected': False,
            'confidence': 0.0,
            'method_used': 'unknown',
            'enhancement_used': False,
            'optical_flow_used': False,
            'flow_features': None,
            'enhancement_result': None
        }
        
        if eye_roi is None or eye_roi.size == 0:
            return result
            
        # 1. 基础墨镜检测
        sunglass_status, sunglass_confidence = self.sunglass_detector.detect(eye_roi)
        result['sunglass_status'] = sunglass_status
        result['sunglass_confidence'] = sunglass_confidence
        
        # 2. 图像增强
        enhancement_result = None
        if self.use_enhancement:
            enhancement_result = self.enhancer.enhance(eye_roi)
            result['enhancement_result'] = enhancement_result
            result['enhancement_used'] = True
            
        # 3. 光流分析
        flow_features = None
        if self.use_optical_flow and full_frame_gray is not None:
            flow_features = self.flow_tracker.track(full_frame_gray, eye_roi)
            result['flow_features'] = flow_features
            result['optical_flow_used'] = True
            
        # 4. 综合判断眼睛状态
        if sunglass_status == SunglassStatus.NO_SUNGLASSES:
            # 未戴墨镜，直接使用增强后的结果
            if enhancement_result:
                result['eye_status'] = enhancement_result.eye_status
                result['eye_openness'] = enhancement_result.eye_openness
                result['confidence'] = self.CONFIDENCE_HIGH
                result['method_used'] = 'direct_detection'
            else:
                result['eye_openness'] = 0.5
                result['confidence'] = self.CONFIDENCE_MEDIUM
                
        elif sunglass_status == SunglassStatus.TRANSPARENT:
            # 透明墨镜，增强后可能可见
            if enhancement_result:
                # 质量提升了多少？
                quality_improvement = enhancement_result.enhanced_quality - enhancement_result.original_quality
                
                if quality_improvement > 0.2:
                    # 增强效果好，使用增强结果
                    result['eye_status'] = enhancement_result.eye_status
                    result['eye_openness'] = enhancement_result.eye_openness
                    result['confidence'] = self.CONFIDENCE_MEDIUM + min(quality_improvement, 0.3)
                    result['method_used'] = 'enhanced_detection'
                else:
                    # 增强效果一般，结合光流
                    result['eye_openness'] = self._combine_openness(enhancement_result, flow_features)
                    result['eye_status'] = self.enhancer._get_eye_status(result['eye_openness'])
                    result['confidence'] = self.CONFIDENCE_MEDIUM
                    result['method_used'] = 'combined'
            else:
                result['eye_openness'] = 0.5
                result['confidence'] = 0.3
                
        else:  # DARK_SUNGLASSES
            # 深色墨镜，完全依赖光流
            result['method_used'] = 'optical_flow_only'
            result['confidence'] = self.CONFIDENCE_MEDIUM
            
            if flow_features:
                # 根据光流判断
                # 1. 如果没有运动，假设是睁开（或闭上但不动）
                # 2. 如果有眨眼模式，说明有活动
                
                # 基于历史的平均睁开程度
                if len(self._openness_history) > 0:
                    result['eye_openness'] = sum(self._openness_history) / len(self._openness_history)
                else:
                    result['eye_openness'] = 0.5
                    
                # 检测眨眼
                blink_likelihood = flow_features.blink_likelihood
                if blink_likelihood > 0.5:
                    # 可能在眨眼，暂时降低睁开度
                    result['eye_openness'] = max(0.1, result['eye_openness'] - 0.3)
                    
                # 检测眨眼事件
                if flow_features.valid_points > 5:
                    blink_event = self.flow_tracker.detect_blink_event()
                    result['blink_detected'] = blink_event
                    
                    if blink_event:
                        current_time = time.time()
                        if current_time - self._last_blink_time > 0.2:  # 200ms内不重复计数
                            self.blink_count += 1
                            self._last_blink_time = current_time
                            # 眨眼后眼睛通常是睁开的
                            result['eye_openness'] = 0.8
                            
        else:
            result['eye_openness'] = 0.5
            result['confidence'] = 0.2
            
        # 平滑处理
        self._openness_history.append(result['eye_openness'])
        if len(self._openness_history) >= 3:
            smoothed = sum(list(self._openness_history)[-3:]) / 3
            result['eye_openness'] = smoothed
            result['eye_status'] = self.enhancer._get_eye_status(smoothed)
            
        # 记录状态
        self._status_history.append({
            'time': time.time(),
            'openness': result['eye_openness'],
            'status': result['eye_status']
        })
        
        return result
    
    def _combine_openness(self,
                           enhancement_result: EyeEnhancementResult,
                           flow_features: Optional[OpticalFlowFeatures]) -> float:
        """
        结合图像增强和光流结果
        """
        base_openness = enhancement_result.eye_openness if enhancement_result else 0.5
        
        if flow_features is None:
            return base_openness
            
        # 光流运动很大，可能是眨眼
        if flow_features.blink_likelihood > 0.5:
            return max(0.2, base_openness - 0.2)
            
        # 运动很小，可能是稳定状态
        if flow_features.motion_intensity < 0.2:
            # 保持不变
            return base_openness
            
        return base_openness
    
    def get_blink_frequency(self, window_seconds: float = 60.0) -> float:
        """
        获取眨眼频率（次/分钟）
        
        参数:
            window_seconds: 计算窗口（秒）
            
        返回:
            眨眼频率
        """
        if len(self._status_history) < 2:
            return 0.0
            
        current_time = time.time()
        
        # 统计窗口内的眨眼
        # 注意：这里使用的是检测到的眨眼事件，不是完美的
        # 更准确的方法需要专门的眨眼检测器
        
        # 简化：返回历史平均
        elapsed = current_time - self._status_history[0]['time']
        if elapsed > 0:
            # 估算：假设检测到的眨眼事件
            # 这里需要更精确的计算
            return self.blink_count * 60.0 / max(elapsed, 1.0)
            
        return 0.0
    
    def get_average_openness(self, window_frames: int = 10) -> float:
        """
        获取平均睁开程度
        
        参数:
            window_frames: 窗口帧数
            
        返回:
            平均睁开程度
        """
        if len(self._openness_history) == 0:
            return 0.5
            
        recent = list(self._openness_history)[-min(window_frames, len(self._openness_history)):]
        return sum(recent) / len(recent)
    
    def calculate_ear_equivalent(self) -> float:
        """
        计算EAR等价物（用于兼容传统系统）
        将睁开程度映射到EAR值范围
        
        返回:
            等价EAR值 (0.0 - 0.5左右)
        """
        openness = self.get_average_openness()
        
        # 映射：
        # 0.0 完全闭合 -> ~0.10 (EAR)
        # 0.5 半睁 -> ~0.22 (EAR)
        # 1.0 完全睁开 -> ~0.35 (EAR)
        
        ear_min = 0.10
        ear_max = 0.35
        
        ear_equivalent = ear_min + openness * (ear_max - ear_min)
        
        return ear_equivalent
    
    def reset(self):
        """
        重置状态
        """
        self.flow_tracker.reset()
        self._status_history.clear()
        self._openness_history.clear()
        self.blink_count = 0
        self._last_blink_time = 0.0


class SunglassVisualizer:
    """
    墨镜检测可视化器
    """
    
    @staticmethod
    def draw_status(frame: np.ndarray,
                     detection_result: Dict,
                     position: Tuple[int, int] = (10, 60)) -> np.ndarray:
        """
        在帧上绘制检测状态
        
        参数:
            frame: 输入帧
            detection_result: 检测结果
            position: 绘制位置 (x, y)
            
        返回:
            绘制后的帧
        """
        display_frame = frame.copy()
        x, y = position
        line_height = 20
        
        # 墨镜状态
        sunglass_status = detection_result.get('sunglass_status', SunglassStatus.UNKNOWN)
        sunglass_confidence = detection_result.get('sunglass_confidence', 0.0)
        
        status_text = {
            SunglassStatus.UNKNOWN: '未知',
            SunglassStatus.NO_SUNGLASSES: '未戴墨镜',
            SunglassStatus.TRANSPARENT: '浅色墨镜',
            SunglassStatus.DARK_SUNGLASSES: '深色墨镜'
        }
        
        status_colors = {
            SunglassStatus.UNKNOWN: (128, 128, 128),
            SunglassStatus.NO_SUNGLASSES: (0, 255, 0),
            SunglassStatus.TRANSPARENT: (0, 255, 255),
            SunglassStatus.DARK_SUNGLASSES: (0, 0, 255)
        }
        
        # 标题
        cv2.putText(display_frame, "【墨镜穿透检测】",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += line_height
        
        # 墨镜状态
        color = status_colors.get(sunglass_status, (128, 128, 128))
        text = status_text.get(sunglass_status, '未知')
        cv2.putText(display_frame, f"墨镜: {text} ({sunglass_confidence:.0%})",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += line_height
        
        # 眼睛状态
        eye_status = detection_result.get('eye_status', EyeStatus.UNKNOWN)
        eye_openness = detection_result.get('eye_openness', 0.5)
        
        eye_text = {
            EyeStatus.UNKNOWN: '未知',
            EyeStatus.OPEN: '睁开',
            EyeStatus.PARTIALLY_OPEN: '半睁',
            EyeStatus.CLOSED: '闭合'
        }
        
        eye_color = {
            EyeStatus.UNKNOWN: (128, 128, 128),
            EyeStatus.OPEN: (0, 255, 0),
            EyeStatus.PARTIALLY_OPEN: (0, 255, 255),
            EyeStatus.CLOSED: (0, 0, 255)
        }
        
        color = eye_color.get(eye_status, (128, 128, 128))
        text = eye_text.get(eye_status, '未知')
        cv2.putText(display_frame, f"眼睛: {text} (睁开度: {eye_openness:.0%})",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += line_height
        
        # 方法
        method = detection_result.get('method_used', 'unknown')
        method_text = {
            'direct_detection': '直接检测',
            'enhanced_detection': '增强检测',
            'combined': '混合方法',
            'optical_flow_only': '光流分析',
            'unknown': '未知'
        }
        
        cv2.putText(display_frame, f"方法: {method_text.get(method, method)}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_height
        
        # 光流信息
        if detection_result.get('optical_flow_used', False):
            flow = detection_result.get('flow_features')
            if flow:
                cv2.putText(display_frame, 
                           f"光流: 运动强度={flow.motion_intensity:.2f}, 垂直分量={flow.vertical_flow:.2f}",
                           (x, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
                y += line_height
                
                if flow.blink_likelihood > 0.3:
                    cv2.putText(display_frame,
                               f"眨眼可能性: {flow.blink_likelihood:.0%}",
                               (x, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
                    y += line_height
                    
        # 眨眼检测
        if detection_result.get('blink_detected', False):
            cv2.putText(display_frame, "*** 检测到眨眼 ***",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            y += line_height
            
        # 等价EAR（用于兼容传统系统）
        if 'ear_equivalent' in detection_result:
            cv2.putText(display_frame, f"等价EAR: {detection_result['ear_equivalent']:.3f}",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                       
        return display_frame
