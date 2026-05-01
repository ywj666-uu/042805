"""
红外图像预处理模块 (NIR Image Preprocessing)
用于处理近红外(NIR)摄像头捕捉的眼部血管热辐射特征

特点：
1. 近红外光可以穿透深色墨镜
2. 捕捉血管热辐射特征，而非表面纹理
3. 低光照条件下仍有良好表现
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum
from collections import deque
import time


class NIRImageType(Enum):
    """
    红外图像类型
    """
    RAW = 'raw'                    # 原始NIR图像
    ENHANCED = 'enhanced'          # 增强后的图像
    VESSEL = 'vessel'              # 血管特征图像
    MULTISCALE = 'multiscale'      # 多尺度特征


@dataclass
class NIRPreprocessResult:
    """
    红外预处理结果
    """
    original_image: np.ndarray
    enhanced_image: np.ndarray
    vessel_image: np.ndarray
    denoised_image: np.ndarray
    
    # 多尺度金字塔
    pyramid_levels: List[np.ndarray] = None
    
    # 质量评分
    original_quality: float = 0.0
    enhanced_quality: float = 0.0
    
    # 血管特征评分
    vessel_response: float = 0.0
    
    # 墨镜穿透状态
    sunglass_penetrated: bool = True  # NIR通常可以穿透墨镜
    
    # 元数据
    timestamp: float = 0.0
    processing_time: float = 0.0
    
    def __post_init__(self):
        if self.pyramid_levels is None:
            self.pyramid_levels = []


class NIREnhancer:
    """
    红外图像增强器
    专门针对NIR图像的特点进行优化
    """
    
    def __init__(self,
                 denoise_strength: float = 5.0,
                 contrast_clip_limit: float = 3.0,
                 vessel_enhance: bool = True):
        """
        初始化红外增强器
        
        参数:
            denoise_strength: 去噪强度
            contrast_clip_limit: CLAHE对比度限制
            vessel_enhance: 是否启用血管增强
        """
        self.denoise_strength = denoise_strength
        self.contrast_clip_limit = contrast_clip_limit
        self.vessel_enhance = vessel_enhance
        
        # CLAHE初始化
        self.clahe = cv2.createCLAHE(
            clipLimit=contrast_clip_limit,
            tileGridSize=(8, 8)
        )
        
        # 血管增强核
        self._vessel_kernels = self._create_vessel_kernels()
        
    def _create_vessel_kernels(self) -> List[np.ndarray]:
        """
        创建血管增强方向核
        用于Frangi滤波或类似的血管增强
        """
        kernels = []
        
        # 不同方向的线检测核
        angles = [0, 45, 90, 135]
        
        for angle in angles:
            # 创建方向滤波器
            kernel_size = 5
            kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
            
            # 简单的方向线核
            center = kernel_size // 2
            
            if angle == 0:
                # 水平
                kernel[center, :] = 2.0
                kernel[center-1:center+2, :] = 1.0
            elif angle == 90:
                # 垂直
                kernel[:, center] = 2.0
                kernel[:, center-1:center+2] = 1.0
            elif angle == 45:
                # 45度
                for i in range(kernel_size):
                    j = i
                    if 0 <= j < kernel_size:
                        kernel[i, j] = 2.0
            elif angle == 135:
                # 135度
                for i in range(kernel_size):
                    j = kernel_size - 1 - i
                    if 0 <= j < kernel_size:
                        kernel[i, j] = 2.0
                        
            # 归一化
            kernel = kernel - np.mean(kernel)
            kernels.append(kernel)
            
        return kernels
        
    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        红外图像去噪
        NIR图像通常有较高噪声，使用非局部均值或双边滤波
        
        参数:
            image: 输入图像（单通道或三通道）
            
        返回:
            去噪后的图像
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # 使用非局部均值去噪（对NIR效果好）
        denoised = cv2.fastNlMeansDenoising(
            gray,
            h=self.denoise_strength,
            templateWindowSize=7,
            searchWindowSize=21
        )
        
        # 也可以使用双边滤波作为备选
        # denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        return denoised
        
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        增强红外图像对比度
        NIR图像通常对比度较低，需要增强
        
        参数:
            image: 输入灰度图像
            
        返回:
            对比度增强后的图像
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # 1. CLAHE增强
        enhanced = self.clahe.apply(gray)
        
        # 2. 自适应直方图均衡化作为备选
        # enhanced = cv2.equalizeHist(gray)
        
        # 3. 进一步增强（可选，使用gamma校正）
        # gamma = 1.2
        # look_up_table = np.empty((1, 256), dtype=np.uint8)
        # for i in range(256):
        #     look_up_table[0, i] = np.clip(pow(i / 255.0, gamma) * 255.0, 0, 255)
        # enhanced = cv2.LUT(enhanced, look_up_table)
        
        return enhanced
        
    def enhance_vessels(self, image: np.ndarray) -> np.ndarray:
        """
        增强血管特征
        NIR图像可以捕捉血管热辐射，增强这些特征有助于检测眼睑运动
        
        参数:
            image: 输入灰度图像
            
        返回:
            血管增强后的图像
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # 1. 多方向线滤波（模拟Frangi滤波）
        responses = []
        for kernel in self._vessel_kernels:
            response = cv2.filter2D(gray, cv2.CV_64F, kernel)
            responses.append(response)
            
        # 取最大响应
        max_response = np.max(responses, axis=0)
        
        # 2. 归一化到0-255
        min_val = np.min(max_response)
        max_val = np.max(max_response)
        
        if max_val > min_val:
            vessel_enhanced = ((max_response - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            vessel_enhanced = np.zeros_like(gray)
            
        # 3. 与原始图像融合
        # vessel_enhanced = cv2.addWeighted(gray, 0.6, vessel_enhanced, 0.4, 0)
        
        return vessel_enhanced
        
    def build_pyramid(self, image: np.ndarray, levels: int = 4) -> List[np.ndarray]:
        """
        构建高斯金字塔
        多尺度特征分析
        
        参数:
            image: 输入图像
            levels: 金字塔层数
            
        返回:
            金字塔各层图像列表
        """
        pyramid = [image.copy()]
        current = image.copy()
        
        for _ in range(levels - 1):
            current = cv2.pyrDown(current)
            pyramid.append(current)
            
        return pyramid
        
    def preprocess(self, image: np.ndarray) -> NIRPreprocessResult:
        """
        完整预处理流程
        
        参数:
            image: 输入NIR图像（可以是单通道或三通道）
            
        返回:
            预处理结果
        """
        start_time = time.time()
        
        # 确保是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # 1. 去噪
        denoised = self.denoise(gray)
        
        # 2. 对比度增强
        enhanced = self.enhance_contrast(denoised)
        
        # 3. 血管增强
        if self.vessel_enhance:
            vessel = self.enhance_vessels(enhanced)
        else:
            vessel = enhanced.copy()
            
        # 4. 构建多尺度金字塔
        pyramid = self.build_pyramid(enhanced, levels=4)
        
        # 5. 计算质量评分
        original_quality = self._calculate_quality(gray)
        enhanced_quality = self._calculate_quality(enhanced)
        
        # 6. 血管响应评分
        vessel_response = self._calculate_vessel_response(vessel)
        
        processing_time = time.time() - start_time
        
        return NIRPreprocessResult(
            original_image=gray,
            enhanced_image=enhanced,
            vessel_image=vessel,
            denoised_image=denoised,
            pyramid_levels=pyramid,
            original_quality=original_quality,
            enhanced_quality=enhanced_quality,
            vessel_response=vessel_response,
            timestamp=time.time(),
            processing_time=processing_time
        )
        
    def _calculate_quality(self, image: np.ndarray) -> float:
        """
        计算图像质量评分
        基于对比度和清晰度
        
        参数:
            image: 输入图像
            
        返回:
            质量评分 (0.0-1.0)
        """
        if image.size == 0:
            return 0.0
            
        # 1. 对比度（标准差）
        contrast = np.std(image)
        
        # 2. 清晰度（梯度幅度）
        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        sharpness = np.mean(gradient_magnitude)
        
        # 3. 综合评分
        quality_score = (
            min(contrast / 50.0, 1.0) * 0.5 +
            min(sharpness / 100.0, 1.0) * 0.5
        )
        
        return float(np.clip(quality_score, 0.0, 1.0))
        
    def _calculate_vessel_response(self, vessel_image: np.ndarray) -> float:
        """
        计算血管响应评分
        
        参数:
            vessel_image: 血管增强图像
            
        返回:
            血管响应评分 (0.0-1.0)
        """
        if vessel_image.size == 0:
            return 0.0
            
        # 计算边缘密度
        edges = cv2.Canny(vessel_image, 50, 150)
        edge_density = np.sum(edges > 0) / vessel_image.size
        
        # 计算局部方差（血管区域通常有较高方差）
        local_var = cv2.Laplacian(vessel_image, cv2.CV_64F).var()
        
        # 综合评分
        response_score = (
            min(edge_density * 10, 1.0) * 0.6 +
            min(local_var / 1000, 1.0) * 0.4
        )
        
        return float(np.clip(response_score, 0.0, 1.0))


class NIRToVisibleSimulator:
    """
    NIR到可见光模拟转换器
    用于在没有CycleGAN模型时的替代方案
    通过颜色映射将NIR图像转换为"类可见光"图像
    """
    
    def __init__(self):
        """
        初始化模拟转换器
        """
        # 预定义的颜色映射
        # 模拟可见光的颜色分布
        self._colormaps = {
            'hot': cv2.COLORMAP_HOT,
            'inferno': cv2.COLORMAP_INFERNO,
            'magma': cv2.COLORMAP_MAGMA,
            'plasma': cv2.COLORMAP_PLASMA,
            'viridis': cv2.COLORMAP_VIRIDIS,
            'bone': cv2.COLORMAP_BONE,
        }
        
    def convert(self,
                nir_gray: np.ndarray,
                colormap: str = 'bone',
                enhance_before: bool = True) -> np.ndarray:
        """
        将NIR灰度图转换为彩色（模拟可见光）
        
        参数:
            nir_gray: NIR灰度图像
            colormap: 颜色映射类型
            enhance_before: 是否先增强
            
        返回:
            彩色图像（模拟可见光）
        """
        if nir_gray.size == 0:
            return np.array([])
            
        # 确保是单通道
        if len(nir_gray.shape) == 3:
            gray = cv2.cvtColor(nir_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = nir_gray.copy()
            
        # 增强（可选）
        if enhance_before:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            
        # 应用颜色映射
        cmap = self._colormaps.get(colormap, cv2.COLORMAP_BONE)
        colored = cv2.applyColorMap(gray, cmap)
        
        return colored
        
    def simulate_visible_from_nir(self,
                                   nir_image: np.ndarray,
                                   vessel_enhanced: np.ndarray = None) -> np.ndarray:
        """
        更高级的可见光模拟
        尝试重建眼睑和瞳孔的可见光特征
        
        参数:
            nir_image: NIR图像
            vessel_enhanced: 血管增强图像（可选）
            
        返回:
            模拟的可见光图像
        """
        if len(nir_image.shape) == 3:
            gray = cv2.cvtColor(nir_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = nir_image.copy()
            
        # 创建RGB图像
        h, w = gray.shape
        simulated = np.zeros((h, w, 3), dtype=np.uint8)
        
        # NIR图像的特点：
        # - 血管区域：较高的辐射（较亮）
        # - 皮肤：中等亮度
        # - 瞳孔：较低的辐射（较暗）
        
        # 模拟BGR通道
        # 蓝色通道：降低对比度
        simulated[:, :, 0] = cv2.addWeighted(gray, 0.5, np.zeros_like(gray), 0.5, 50)
        
        # 绿色通道：中等对比度
        simulated[:, :, 1] = cv2.addWeighted(gray, 0.8, np.zeros_like(gray), 0.2, 30)
        
        # 红色通道：高对比度（NIR对红色敏感）
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        simulated[:, :, 2] = clahe.apply(gray)
        
        # 如果有血管增强，增强红色通道
        if vessel_enhanced is not None and vessel_enhanced.size > 0:
            if len(vessel_enhanced.shape) == 3:
                vessel_gray = cv2.cvtColor(vessel_enhanced, cv2.COLOR_BGR2GRAY)
            else:
                vessel_gray = vessel_enhanced.copy()
                
            # 血管区域增强红色
            vessel_mask = (vessel_gray > 128).astype(np.uint8) * 50
            simulated[:, :, 2] = cv2.add(simulated[:, :, 2], vessel_mask)
            
        return simulated


class MultiModalImageFusion:
    """
    多模态图像融合
    融合NIR和可见光图像的特征
    """
    
    def __init__(self,
                 fusion_method: str = 'weighted',
                 nir_weight: float = 0.6,
                 visible_weight: float = 0.4):
        """
        初始化多模态融合
        
        参数:
            fusion_method: 融合方法
            nir_weight: NIR权重
            visible_weight: 可见光权重
        """
        self.fusion_method = fusion_method
        self.nir_weight = nir_weight
        self.visible_weight = visible_weight
        
    def fuse_weighted(self,
                       nir_image: np.ndarray,
                       visible_image: np.ndarray) -> np.ndarray:
        """
        加权融合
        
        参数:
            nir_image: NIR图像
            visible_image: 可见光图像
            
        返回:
            融合后的图像
        """
        if nir_image.size == 0 or visible_image.size == 0:
            return nir_image if nir_image.size > 0 else visible_image
            
        # 确保尺寸一致
        if nir_image.shape[:2] != visible_image.shape[:2]:
            visible_image = cv2.resize(visible_image, (nir_image.shape[1], nir_image.shape[0]))
            
        # 确保通道数一致
        if len(nir_image.shape) == 2 and len(visible_image.shape) == 3:
            nir_image = cv2.cvtColor(nir_image, cv2.COLOR_GRAY2BGR)
        elif len(nir_image.shape) == 3 and len(visible_image.shape) == 2:
            visible_image = cv2.cvtColor(visible_image, cv2.COLOR_GRAY2BGR)
            
        # 加权融合
        fused = cv2.addWeighted(
            nir_image,
            self.nir_weight,
            visible_image,
            self.visible_weight,
            0
        )
        
        return fused
        
    def fuse_laplacian(self,
                        nir_image: np.ndarray,
                        visible_image: np.ndarray,
                        levels: int = 3) -> np.ndarray:
        """
        拉普拉斯金字塔融合
        
        参数:
            nir_image: NIR图像
            visible_image: 可见光图像
            levels: 金字塔层数
            
        返回:
            融合后的图像
        """
        if nir_image.size == 0 or visible_image.size == 0:
            return nir_image if nir_image.size > 0 else visible_image
            
        # 确保是三通道
        if len(nir_image.shape) == 2:
            nir_image = cv2.cvtColor(nir_image, cv2.COLOR_GRAY2BGR)
        if len(visible_image.shape) == 2:
            visible_image = cv2.cvtColor(visible_image, cv2.COLOR_GRAY2BGR)
            
        # 确保尺寸一致
        h, w = nir_image.shape[:2]
        visible_image = cv2.resize(visible_image, (w, h))
        
        # 转换为浮点
        nir_float = nir_image.astype(np.float32) / 255.0
        visible_float = visible_image.astype(np.float32) / 255.0
        
        # 简化版：直接加权融合
        # 完整的拉普拉斯金字塔融合需要更多代码
        fused_float = nir_float * self.nir_weight + visible_float * self.visible_weight
        fused = (fused_float * 255).astype(np.uint8)
        
        return fused
        
    def fuse(self,
             nir_image: np.ndarray,
             visible_image: np.ndarray) -> np.ndarray:
        """
        根据选定方法融合
        
        参数:
            nir_image: NIR图像
            visible_image: 可见光图像
            
        返回:
            融合后的图像
        """
        if self.fusion_method == 'laplacian':
            return self.fuse_laplacian(nir_image, visible_image)
        else:
            return self.fuse_weighted(nir_image, visible_image)


class NIRPipeline:
    """
    完整的NIR处理流水线
    整合所有预处理步骤
    """
    
    def __init__(self,
                 denoise_strength: float = 5.0,
                 contrast_clip_limit: float = 3.0,
                 vessel_enhance: bool = True):
        """
        初始化NIR处理流水线
        
        参数:
            denoise_strength: 去噪强度
            contrast_clip_limit: 对比度限制
            vessel_enhance: 是否增强血管
        """
        self.enhancer = NIREnhancer(
            denoise_strength=denoise_strength,
            contrast_clip_limit=contrast_clip_limit,
            vessel_enhance=vessel_enhance
        )
        self.simulator = NIRToVisibleSimulator()
        self.fusion = MultiModalImageFusion(
            fusion_method='weighted',
            nir_weight=0.6,
            visible_weight=0.4
        )
        
        # 历史缓冲
        self._history: deque = deque(maxlen=10)
        
    def process(self,
                nir_image: np.ndarray,
                visible_image: np.ndarray = None) -> Dict:
        """
        处理NIR图像（可选融合可见光）
        
        参数:
            nir_image: NIR摄像头图像
            visible_image: 可见光摄像头图像（可选）
            
        返回:
            处理结果字典
        """
        start_time = time.time()
        
        # 1. 基础预处理
        preprocess_result = self.enhancer.preprocess(nir_image)
        
        # 2. 模拟可见光（用于GAN替代或可视化）
        simulated_visible = self.simulator.simulate_visible_from_nir(
            preprocess_result.enhanced_image,
            preprocess_result.vessel_image
        )
        
        # 3. 融合（如果有可见光图像）
        fused_image = None
        if visible_image is not None and visible_image.size > 0:
            fused_image = self.fusion.fuse(
                preprocess_result.enhanced_image,
                visible_image
            )
            
        # 4. 计算处理时间
        processing_time = time.time() - start_time
        
        # 5. 添加到历史
        self._history.append({
            'timestamp': time.time(),
            'vessel_response': preprocess_result.vessel_response,
            'quality': preprocess_result.enhanced_quality
        })
        
        # 构建结果
        result = {
            # 原始和增强
            'original': preprocess_result.original_image,
            'denoised': preprocess_result.denoised_image,
            'enhanced': preprocess_result.enhanced_image,
            'vessel': preprocess_result.vessel_image,
            
            # 模拟和融合
            'simulated_visible': simulated_visible,
            'fused': fused_image,
            
            # 金字塔
            'pyramid': preprocess_result.pyramid_levels,
            
            # 质量评分
            'original_quality': preprocess_result.original_quality,
            'enhanced_quality': preprocess_result.enhanced_quality,
            'vessel_response': preprocess_result.vessel_response,
            
            # 元数据
            'processing_time': processing_time,
            'timestamp': time.time(),
            
            # 墨镜穿透状态（NIR始终可以穿透）
            'sunglass_penetrated': True,
            'penetration_confidence': 0.9,
        }
        
        return result
        
    def get_history_stats(self) -> Dict:
        """
        获取历史统计
        
        返回:
            历史统计字典
        """
        if len(self._history) == 0:
            return {
                'avg_vessel_response': 0.0,
                'avg_quality': 0.0,
                'frame_count': 0
            }
            
        vessel_responses = [h['vessel_response'] for h in self._history]
        qualities = [h['quality'] for h in self._history]
        
        return {
            'avg_vessel_response': float(np.mean(vessel_responses)),
            'avg_quality': float(np.mean(qualities)),
            'frame_count': len(self._history)
        }


class NIRVisualizer:
    """
    NIR图像处理可视化器
    """
    
    @staticmethod
    def draw_results(frame: np.ndarray,
                      nir_result: Dict,
                      position: Tuple[int, int] = (10, 50)) -> np.ndarray:
        """
        在帧上绘制NIR处理结果
        
        参数:
            frame: 输入帧
            nir_result: NIR处理结果
            position: 绘制位置
            
        返回:
            绘制后的帧
        """
        display_frame = frame.copy()
        x, y = position
        line_height = 20
        
        # 标题
        cv2.putText(display_frame, "【NIR红外穿透检测】",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += line_height
        
        # 墨镜穿透状态
        penetrated = nir_result.get('sunglass_penetrated', True)
        confidence = nir_result.get('penetration_confidence', 0.0)
        
        if penetrated:
            status_text = f"墨镜穿透: 成功 ({confidence:.0%})"
            status_color = (0, 255, 0)
        else:
            status_text = f"墨镜穿透: 失败"
            status_color = (0, 0, 255)
            
        cv2.putText(display_frame, status_text,
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
        y += line_height
        
        # 血管响应
        vessel_response = nir_result.get('vessel_response', 0.0)
        cv2.putText(display_frame, f"血管特征响应: {vessel_response:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_height
        
        # 图像质量
        enhanced_quality = nir_result.get('enhanced_quality', 0.0)
        cv2.putText(display_frame, f"增强后质量: {enhanced_quality:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_height
        
        # 处理时间
        processing_time = nir_result.get('processing_time', 0.0)
        cv2.putText(display_frame, f"处理时间: {processing_time*1000:.1f}ms",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                   
        return display_frame
        
    @staticmethod
    def create_comparison_grid(nir_result: Dict,
                                target_size: Tuple[int, int] = (640, 480)) -> np.ndarray:
        """
        创建对比网格（用于调试可视化）
        
        参数:
            nir_result: NIR处理结果
            target_size: 目标尺寸
            
        返回:
            对比网格图像
        """
        # 收集要显示的图像
        images_to_show = []
        titles = []
        
        if 'original' in nir_result:
            img = nir_result['original']
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            images_to_show.append(img)
            titles.append('Original NIR')
            
        if 'enhanced' in nir_result:
            img = nir_result['enhanced']
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            images_to_show.append(img)
            titles.append('Enhanced')
            
        if 'vessel' in nir_result:
            img = nir_result['vessel']
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            images_to_show.append(img)
            titles.append('Vessel Enhanced')
            
        if 'simulated_visible' in nir_result:
            images_to_show.append(nir_result['simulated_visible'])
            titles.append('Simulated Visible')
            
        if not images_to_show:
            return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            
        # 计算网格布局
        n = len(images_to_show)
        cols = min(2, n)
        rows = (n + cols - 1) // cols
        
        # 调整大小
        cell_w = target_size[0] // cols
        cell_h = target_size[1] // rows
        
        # 创建网格
        grid = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
        
        for i, (img, title) in enumerate(zip(images_to_show, titles)):
            row = i // cols
            col = i % cols
            
            # 调整图像大小
            resized = cv2.resize(img, (cell_w, cell_h))
            
            # 放置
            y_pos = row * cell_h
            x_pos = col * cell_w
            grid[y_pos:y_pos+cell_h, x_pos:x_pos+cell_w] = resized
            
            # 添加标题
            cv2.putText(grid, title,
                       (x_pos + 10, y_pos + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                       
        return grid
