"""
可见光-红外双流输入机制
Dual-Spectral Input Mechanism

用于长春2026年智能座舱的双光谱摄像头：
1. 可见光摄像头：捕捉纹理细节，暗光下有效
2. 近红外(NIR)摄像头：捕捉血管热辐射，强光下有效
3. 同步对齐和联合预处理
4. 光照条件评估
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque
import os
import time


class IlluminationCondition(Enum):
    """
    光照条件
    """
    UNKNOWN = 'unknown'
    DARK = 'dark'           # 暗光（夜间、隧道）
    LOW = 'low'             # 低光（黄昏、黎明）
    NORMAL = 'normal'       # 正常光照（白天室内/阴天）
    BRIGHT = 'bright'       # 明亮（晴天）
    EXTREME = 'extreme'     # 极端强光（正午直射、逆光）


class CameraType(Enum):
    """
    摄像头类型
    """
    VISIBLE = 'visible'     # 可见光
    NIR = 'nir'             # 近红外


@dataclass
class DualSpectralFrame:
    """
    双光谱帧对
    """
    # 可见光图像
    visible_frame: np.ndarray = None
    visible_gray: np.ndarray = None
    
    # NIR图像
    nir_frame: np.ndarray = None
    nir_gray: np.ndarray = None
    
    # 对齐后的图像
    aligned_visible: np.ndarray = None
    aligned_nir: np.ndarray = None
    
    # 眼部ROI
    visible_eye_roi: np.ndarray = None
    nir_eye_roi: np.ndarray = None
    
    # 光照条件
    illumination: IlluminationCondition = IlluminationCondition.UNKNOWN
    illumination_score: float = 0.5  # 0.0-1.0, 0=最暗, 1=最亮
    
    # 质量评分
    visible_quality: float = 0.0
    nir_quality: float = 0.0
    
    # 时间戳
    timestamp: float = 0.0
    sync_latency: float = 0.0  # 两帧间的延迟


@dataclass
class IlluminationMetrics:
    """
    光照度量指标
    """
    # 亮度指标
    mean_brightness: float = 0.0
    std_brightness: float = 0.0
    min_brightness: float = 0.0
    max_brightness: float = 0.0
    
    # 动态范围
    dynamic_range: float = 0.0
    
    # 过曝/欠曝比例
    overexposed_ratio: float = 0.0
    underexposed_ratio: float = 0.0
    
    # 对比度
    contrast: float = 0.0
    
    # 光照条件
    condition: IlluminationCondition = IlluminationCondition.NORMAL
    score: float = 0.5


class DualSpectralCameraManager:
    """
    双光谱摄像头管理器
    管理可见光和NIR摄像头的同步捕获
    """
    
    def __init__(self,
                 visible_camera_index: int = 0,
                 nir_camera_index: int = 1,
                 frame_width: int = 640,
                 frame_height: int = 480,
                 fps: int = 30,
                 auto_exposure: bool = True):
        """
        初始化双光谱摄像头管理器
        
        参数:
            visible_camera_index: 可见光摄像头索引
            nir_camera_index: NIR摄像头索引
            frame_width: 帧宽度
            frame_height: 帧高度
            fps: 帧率
            auto_exposure: 是否自动曝光
        """
        self.visible_camera_index = visible_camera_index
        self.nir_camera_index = nir_camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.auto_exposure = auto_exposure
        
        # 摄像头对象
        self.visible_cap = None
        self.nir_cap = None
        
        # 同步缓冲
        self._visible_buffer: deque = deque(maxlen=5)
        self._nir_buffer: deque = deque(maxlen=5)
        
        # 统计
        self._frame_count = 0
        self._sync_errors = 0
        
        print(f"[双光谱摄像头管理器] 初始化完成")
        print(f"[双光谱摄像头管理器] 可见光摄像头索引: {visible_camera_index}")
        print(f"[双光谱摄像头管理器] NIR摄像头索引: {nir_camera_index}")
        
    def open(self) -> bool:
        """
        打开摄像头
        
        返回:
            是否成功
        """
        success = True
        
        # 打开可见光摄像头
        if self.visible_camera_index is not None:
            self.visible_cap = cv2.VideoCapture(self.visible_camera_index)
            if not self.visible_cap.isOpened():
                print(f"[双光谱摄像头管理器] 警告: 无法打开可见光摄像头 (索引 {self.visible_camera_index})")
                self.visible_cap = None
                success = False
            else:
                self._configure_camera(self.visible_cap)
                print(f"[双光谱摄像头管理器] 可见光摄像头已打开")
                
        # 打开NIR摄像头
        if self.nir_camera_index is not None:
            self.nir_cap = cv2.VideoCapture(self.nir_camera_index)
            if not self.nir_cap.isOpened():
                print(f"[双光谱摄像头管理器] 警告: 无法打开NIR摄像头 (索引 {self.nir_camera_index})")
                self.nir_cap = None
                success = False
            else:
                self._configure_camera(self.nir_cap)
                print(f"[双光谱摄像头管理器] NIR摄像头已打开")
                
        if not success:
            print(f"[双光谱摄像头管理器] 警告: 部分摄像头打开失败")
            
        return success
        
    def _configure_camera(self, cap: cv2.VideoCapture):
        """
        配置摄像头参数
        """
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        if not self.auto_exposure:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 手动曝光
            
    def read(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        读取一帧（非同步）
        
        返回:
            (可见光帧, NIR帧)
        """
        visible_frame = None
        nir_frame = None
        
        if self.visible_cap is not None:
            ret, frame = self.visible_cap.read()
            if ret:
                visible_frame = frame.copy()
                
        if self.nir_cap is not None:
            ret, frame = self.nir_cap.read()
            if ret:
                nir_frame = frame.copy()
                
        return visible_frame, nir_frame
        
    def read_synced(self, timeout_ms: int = 100) -> DualSpectralFrame:
        """
        读取同步帧对
        
        参数:
            timeout_ms: 超时时间(毫秒)
            
        返回:
            双光谱帧对
        """
        result = DualSpectralFrame(timestamp=time.time())
        
        # 简单的同步策略：读取最新的帧
        visible_frame, nir_frame = self.read()
        
        result.visible_frame = visible_frame
        result.nir_frame = nir_frame
        
        # 转换为灰度
        if visible_frame is not None:
            if len(visible_frame.shape) == 3:
                result.visible_gray = cv2.cvtColor(visible_frame, cv2.COLOR_BGR2GRAY)
            else:
                result.visible_gray = visible_frame.copy()
                
        if nir_frame is not None:
            if len(nir_frame.shape) == 3:
                result.nir_gray = cv2.cvtColor(nir_frame, cv2.COLOR_BGR2GRAY)
            else:
                result.nir_gray = nir_frame.copy()
                
        # 评估光照条件（使用可见光图像）
        if result.visible_gray is not None:
            illum_metrics = IlluminationAnalyzer.analyze(result.visible_gray)
            result.illumination = illum_metrics.condition
            result.illumination_score = illum_metrics.score
            
            # 评估图像质量
            result.visible_quality = self._assess_quality(result.visible_gray, illum_metrics)
        elif result.nir_gray is not None:
            # 没有可见光图像，使用NIR
            illum_metrics = IlluminationAnalyzer.analyze(result.nir_gray)
            result.illumination = illum_metrics.condition
            result.illumination_score = illum_metrics.score
            
        # 评估NIR质量
        if result.nir_gray is not None:
            # NIR质量评估（NIR对光照不敏感）
            nir_illum = IlluminationAnalyzer.analyze(result.nir_gray)
            result.nir_quality = self._assess_nir_quality(result.nir_gray, nir_illum)
            
        self._frame_count += 1
        
        return result
        
    def _assess_quality(self,
                         gray: np.ndarray,
                         illum: IlluminationMetrics) -> float:
        """
        评估可见光图像质量
        
        参数:
            gray: 灰度图
            illum: 光照度量
            
        返回:
            质量评分 (0.0-1.0)
        """
        if gray is None or gray.size == 0:
            return 0.0
            
        # 基础质量：对比度
        contrast_quality = min(illum.contrast / 50.0, 1.0)
        
        # 过曝/欠曝惩罚
        exposure_penalty = (illum.overexposed_ratio + illum.underexposed_ratio) * 2.0
        exposure_quality = max(0.0, 1.0 - exposure_penalty)
        
        # 动态范围
        dr_quality = min(illum.dynamic_range / 200.0, 1.0)
        
        # 综合评分
        quality = (
            contrast_quality * 0.4 +
            exposure_quality * 0.4 +
            dr_quality * 0.2
        )
        
        return quality
        
    def _assess_nir_quality(self,
                             gray: np.ndarray,
                             illum: IlluminationMetrics) -> float:
        """
        评估NIR图像质量
        NIR对光照变化不敏感，质量评估标准不同
        
        参数:
            gray: NIR灰度图
            illum: 光照度量
            
        返回:
            质量评分
        """
        if gray is None or gray.size == 0:
            return 0.0
            
        # NIR质量主要看：
        # 1. 对比度（血管纹理）
        # 2. 噪声水平
        # 3. 结构清晰度
        
        # 对比度
        contrast_quality = min(illum.contrast / 30.0, 1.0)
        
        # 边缘密度（结构清晰度）
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / gray.size
        edge_quality = min(edge_density * 20.0, 1.0)
        
        # 噪声估计（基于高频分量）
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = gray.astype(np.float32) - blurred.astype(np.float32)
        noise_level = np.mean(np.abs(noise))
        noise_quality = max(0.0, 1.0 - noise_level / 30.0)
        
        # 综合评分
        quality = (
            contrast_quality * 0.4 +
            edge_quality * 0.4 +
            noise_quality * 0.2
        )
        
        return quality
        
    def release(self):
        """
        释放摄像头资源
        """
        if self.visible_cap is not None:
            self.visible_cap.release()
            self.visible_cap = None
            
        if self.nir_cap is not None:
            self.nir_cap.release()
            self.nir_cap = None
            
        self._visible_buffer.clear()
        self._nir_buffer.clear()
        
        print(f"[双光谱摄像头管理器] 摄像头已释放")
        print(f"[双光谱摄像头管理器] 总帧数: {self._frame_count}")


class IlluminationAnalyzer:
    """
    光照分析器
    分析图像的光照条件，用于环境自适应推理
    """
    
    # 光照阈值（基于亮度均值，0-255）
    THRESHOLD_DARK = 30       # 暗光
    THRESHOLD_LOW = 70        # 低光
    THRESHOLD_NORMAL_LOW = 100  # 正常下限
    THRESHOLD_NORMAL_HIGH = 180  # 正常上限
    THRESHOLD_BRIGHT = 220    # 明亮
    # 超过240为极端强光
    
    # 过曝/欠曝阈值
    OVEREXPOSED_THRESH = 240
    UNDEREXPOSED_THRESH = 15
    
    @staticmethod
    def analyze(gray_image: np.ndarray) -> IlluminationMetrics:
        """
        分析光照条件
        
        参数:
            gray_image: 灰度图像
            
        返回:
            光照度量指标
        """
        if gray_image is None or gray_image.size == 0:
            return IlluminationMetrics()
            
        # 确保是灰度图
        if len(gray_image.shape) == 3:
            gray = cv2.cvtColor(gray_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = gray_image.copy()
            
        # 计算统计量
        mean_brightness = float(np.mean(gray))
        std_brightness = float(np.std(gray))
        min_brightness = float(np.min(gray))
        max_brightness = float(np.max(gray))
        
        # 动态范围
        dynamic_range = max_brightness - min_brightness
        
        # 过曝比例（像素值 > 240）
        overexposed_ratio = float(np.sum(gray > 240) / gray.size)
        
        # 欠曝比例（像素值 < 15）
        underexposed_ratio = float(np.sum(gray < 15) / gray.size)
        
        # 对比度（使用标准差）
        contrast = std_brightness
        
        # 判断光照条件
        condition, score = IlluminationAnalyzer._classify_illumination(
            mean_brightness,
            overexposed_ratio,
            underexposed_ratio
        )
        
        return IlluminationMetrics(
            mean_brightness=mean_brightness,
            std_brightness=std_brightness,
            min_brightness=min_brightness,
            max_brightness=max_brightness,
            dynamic_range=dynamic_range,
            overexposed_ratio=overexposed_ratio,
            underexposed_ratio=underexposed_ratio,
            contrast=contrast,
            condition=condition,
            score=score
        )
        
    @staticmethod
    def _classify_illumination(mean_brightness: float,
                                overexposed_ratio: float,
                                underexposed_ratio: float) -> Tuple[IlluminationCondition, float]:
        """
        分类光照条件
        
        参数:
            mean_brightness: 平均亮度 (0-255)
            overexposed_ratio: 过曝比例
            underexposed_ratio: 欠曝比例
            
        返回:
            (光照条件, 光照评分 0.0-1.0)
        """
        # 光照评分：0.0=最暗，1.0=最亮
        score = mean_brightness / 255.0
        
        # 极端情况优先判断
        if overexposed_ratio > 0.3:
            # 严重过曝
            return IlluminationCondition.EXTREME, min(score + 0.2, 1.0)
            
        if underexposed_ratio > 0.5:
            # 严重欠曝
            return IlluminationCondition.DARK, max(score - 0.2, 0.0)
            
        # 基于平均亮度分类
        if mean_brightness < 30:
            return IlluminationCondition.DARK, score
        elif mean_brightness < 70:
            return IlluminationCondition.LOW, score
        elif mean_brightness < 180:
            return IlluminationCondition.NORMAL, score
        elif mean_brightness < 230:
            return IlluminationCondition.BRIGHT, score
        else:
            return IlluminationCondition.EXTREME, score
            
    @staticmethod
    def get_modality_weights(illumination: IlluminationCondition) -> Tuple[float, float]:
        """
        获取模态权重
        
        参数:
            illumination: 光照条件
            
        返回:
            (可见光权重, NIR权重)
        """
        # 强光下：NIR更可靠
        # 暗光下：可见光更可靠（需要低光照增强）
        # 正常光：两者融合
        
        weight_map = {
            IlluminationCondition.DARK: (0.7, 0.3),      # 暗光：侧重可见光（低光增强）
            IlluminationCondition.LOW: (0.6, 0.4),       # 低光：略侧重可见光
            IlluminationCondition.NORMAL: (0.5, 0.5),    # 正常：均衡
            IlluminationCondition.BRIGHT: (0.3, 0.7),    # 明亮：侧重NIR
            IlluminationCondition.EXTREME: (0.1, 0.9),   # 极端强光：主要依赖NIR
            IlluminationCondition.UNKNOWN: (0.5, 0.5)     # 未知：均衡
        }
        
        return weight_map.get(illumination, (0.5, 0.5))


class DualSpectralAligner:
    """
    双光谱图像对齐器
    对齐可见光和NIR图像
    """
    
    def __init__(self,
                 method: str = 'homography',
                 max_features: int = 500):
        """
        初始化对齐器
        
        参数:
            method: 对齐方法 ('homography', 'affine', 'translation')
            max_features: 最大特征点数
        """
        self.method = method
        self.max_features = max_features
        
        # 特征检测器
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        # 缓存的变换矩阵（用于视频稳定）
        self._cached_homography = None
        self._cache_count = 0
        
    def align(self,
              source_image: np.ndarray,
              target_image: np.ndarray,
              method: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        对齐图像
        
        参数:
            source_image: 源图像（要变换的图像）
            target_image: 目标图像（参考图像）
            method: 对齐方法（覆盖初始化设置）
            
        返回:
            (对齐后的源图像, 变换矩阵)
        """
        if source_image is None or target_image is None:
            return source_image, None
            
        if source_image.shape != target_image.shape:
            # 尺寸不同，先调整大小
            source_image = cv2.resize(source_image, (target_image.shape[1], target_image.shape[0]))
            
        # 转换为灰度
        if len(source_image.shape) == 3:
            source_gray = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
        else:
            source_gray = source_image.copy()
            
        if len(target_image.shape) == 3:
            target_gray = cv2.cvtColor(target_image, cv2.COLOR_BGR2GRAY)
        else:
            target_gray = target_image.copy()
            
        use_method = method if method is not None else self.method
        
        if use_method == 'homography':
            return self._align_homography(source_image, source_gray, target_gray)
        elif use_method == 'affine':
            return self._align_affine(source_image, source_gray, target_gray)
        else:
            # 简单平移对齐
            return self._align_translation(source_image, source_gray, target_gray)
            
    def _align_homography(self,
                           source_image: np.ndarray,
                           source_gray: np.ndarray,
                           target_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        单应性对齐
        """
        try:
            # 检测特征点
            kp1, des1 = self.orb.detectAndCompute(source_gray, None)
            kp2, des2 = self.orb.detectAndCompute(target_gray, None)
            
            if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
                # 特征点不足，使用缓存或返回原图
                if self._cached_homography is not None:
                    h, w = source_image.shape[:2]
                    aligned = cv2.warpPerspective(source_image, self._cached_homography, (w, h))
                    return aligned, self._cached_homography
                return source_image, None
                
            # 匹配特征
            matches = self.bf.match(des1, des2)
            
            if len(matches) < 4:
                return source_image, None
                
            # 按距离排序
            matches = sorted(matches, key=lambda x: x.distance)
            
            # 取较好的匹配
            good_matches = matches[:min(50, len(matches))]
            
            # 提取点
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            # 计算单应性矩阵
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if H is None:
                return source_image, None
                
            # 应用变换
            h, w = source_image.shape[:2]
            aligned = cv2.warpPerspective(source_image, H, (w, h))
            
            # 缓存变换矩阵（指数移动平均）
            if self._cached_homography is None:
                self._cached_homography = H
            else:
                alpha = 0.3
                self._cached_homography = alpha * H + (1 - alpha) * self._cached_homography
                
            return aligned, H
            
        except Exception as e:
            return source_image, None
            
    def _align_affine(self,
                       source_image: np.ndarray,
                       source_gray: np.ndarray,
                       target_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        仿射对齐
        """
        try:
            # 检测特征点
            kp1, des1 = self.orb.detectAndCompute(source_gray, None)
            kp2, des2 = self.orb.detectAndCompute(target_gray, None)
            
            if des1 is None or des2 is None or len(des1) < 3 or len(des2) < 3:
                return source_image, None
                
            # 匹配特征
            matches = self.bf.match(des1, des2)
            
            if len(matches) < 3:
                return source_image, None
                
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = matches[:min(30, len(matches))]
            
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            # 计算仿射变换
            M, mask = cv2.estimateAffine2D(src_pts, dst_pts)
            
            if M is None:
                return source_image, None
                
            # 应用变换
            h, w = source_image.shape[:2]
            aligned = cv2.warpAffine(source_image, M, (w, h))
            
            return aligned, M
            
        except Exception as e:
            return source_image, None
            
    def _align_translation(self,
                           source_image: np.ndarray,
                           source_gray: np.ndarray,
                           target_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        平移对齐（基于相位相关）
        """
        try:
            # 相位相关计算平移
            shift = cv2.phaseCorrelate(
                np.float32(source_gray),
                np.float32(target_gray)
            )
            
            # 平移矩阵
            dx, dy = shift[0]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            
            # 应用变换
            h, w = source_image.shape[:2]
            aligned = cv2.warpAffine(source_image, M, (w, h))
            
            return aligned, M
            
        except Exception as e:
            return source_image, None
            
    def reset_cache(self):
        """
        重置缓存
        """
        self._cached_homography = None
        self._cache_count = 0


class DualSpectralPreprocessor:
    """
    双光谱预处理器
    对可见光和NIR图像进行联合预处理
    """
    
    def __init__(self,
                 img_size: int = 64,
                 enhance_nir: bool = True,
                 enhance_visible_low_light: bool = True):
        """
        初始化预处理器
        
        参数:
            img_size: 目标图像大小
            enhance_nir: 是否增强NIR图像
            enhance_visible_low_light: 是否增强低光下的可见光图像
        """
        self.img_size = img_size
        self.enhance_nir = enhance_nir
        self.enhance_visible_low_light = enhance_visible_low_light
        
        # CLAHE增强器
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
    def preprocess(self,
                    visible_image: np.ndarray,
                    nir_image: np.ndarray,
                    illumination: IlluminationCondition = IlluminationCondition.NORMAL) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预处理双光谱图像
        
        参数:
            visible_image: 可见光图像
            nir_image: NIR图像
            illumination: 光照条件
            
        返回:
            (可见光张量, NIR张量)
        """
        visible_tensor = None
        nir_tensor = None
        
        # 处理可见光图像
        if visible_image is not None:
            # 转换为灰度
            if len(visible_image.shape) == 3:
                visible_gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
            else:
                visible_gray = visible_image.copy()
                
            # 低光增强
            if self.enhance_visible_low_light and illumination in [IlluminationCondition.DARK, IlluminationCondition.LOW]:
                visible_gray = self._low_light_enhance(visible_gray)
                
            # 调整大小
            visible_gray = cv2.resize(visible_gray, (self.img_size, self.img_size))
            
            # 归一化
            visible_tensor = self._normalize(visible_gray)
            
        # 处理NIR图像
        if nir_image is not None:
            # 转换为灰度
            if len(nir_image.shape) == 3:
                nir_gray = cv2.cvtColor(nir_image, cv2.COLOR_BGR2GRAY)
            else:
                nir_gray = nir_image.copy()
                
            # NIR增强
            if self.enhance_nir:
                nir_gray = self.clahe.apply(nir_gray)
                
            # 调整大小
            nir_gray = cv2.resize(nir_gray, (self.img_size, self.img_size))
            
            # 归一化
            nir_tensor = self._normalize(nir_gray)
            
        return visible_tensor, nir_tensor
        
    def _low_light_enhance(self, gray: np.ndarray) -> np.ndarray:
        """
        低光增强
        
        参数:
            gray: 灰度图像
            
        返回:
            增强后的图像
        """
        # 简单的伽马校正
        gamma = 2.0
        inv_gamma = 1.0 / gamma
        
        # 构建查找表
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype("uint8")
        
        # 应用伽马校正
        enhanced = cv2.LUT(gray, table)
        
        # 轻微CLAHE增强
        enhanced = self.clahe.apply(enhanced)
        
        return enhanced
        
    def _normalize(self, gray: np.ndarray) -> torch.Tensor:
        """
        归一化为张量
        
        参数:
            gray: 灰度图像
            
        返回:
            张量 (1, 1, H, W)
        """
        # 转换为tensor
        tensor = torch.from_numpy(gray).float()
        
        # 归一化到 [-1, 1]
        tensor = tensor / 255.0
        tensor = (tensor - 0.5) / 0.5
        
        # 添加维度
        tensor = tensor.unsqueeze(0).unsqueeze(0)
        
        return tensor
        
    def extract_eye_roi(self,
                         image: np.ndarray,
                         face_box: Tuple[int, int, int, int] = None) -> Optional[np.ndarray]:
        """
        提取眼部ROI
        
        参数:
            image: 输入图像
            face_box: 面部边界框
            
        返回:
            眼部ROI
        """
        if image is None or image.size == 0:
            return None
            
        h, w = image.shape[:2]
        
        if face_box is not None:
            fx, fy, fw, fh = face_box
            
            # 估计眼睛位置（面部上半部分中间）
            eye_y = fy + int(fh * 0.35)
            eye_h = int(fh * 0.3)
            
            # 取两眼区域
            eye_x = fx + int(fw * 0.15)
            eye_w = int(fw * 0.7)
            
            # 边界检查
            eye_x = max(0, eye_x)
            eye_y = max(0, eye_y)
            eye_w = min(w - eye_x, eye_w)
            eye_h = min(h - eye_y, eye_h)
            
            if eye_w > 10 and eye_h > 10:
                return image[eye_y:eye_y+eye_h, eye_x:eye_x+eye_w].copy()
                
        # 默认：图像上半部分中间
        default_x = int(w * 0.25)
        default_y = int(h * 0.2)
        default_w = int(w * 0.5)
        default_h = int(h * 0.3)
        
        default_x = max(0, default_x)
        default_y = max(0, default_y)
        default_w = min(w - default_x, default_w)
        default_h = min(h - default_y, default_h)
        
        if default_w > 10 and default_h > 10:
            return image[default_y:default_y+default_h, default_x:default_x+default_w].copy()
            
        return None
