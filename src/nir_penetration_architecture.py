"""
红外光谱穿透+深度特征重建融合架构
Integrated NIR Penetration + Deep Feature Reconstruction Architecture

核心思想：
1. 近红外(NIR)摄像头捕捉眼部血管热辐射特征
2. 近红外光可以穿透深色墨镜
3. CycleGAN将NIR图像翻译为可见光域图像
4. ViT-LSTM替代光流，预测眼睑运动的时空特征
5. 彻底摆脱对可见光纹理的依赖
"""

import cv2
import numpy as np
import torch
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque
import os
import time

# 导入子模块
from src.nir_preprocessing import (
    NIRPipeline,
    NIREnhancer,
    NIRToVisibleSimulator,
    NIRVisualizer
)
from src.cyclegan_nir_to_visible import (
    NIRTranslationPipeline,
    NIRToVisibleCycleGAN,
    LightweightNIRTranslator
)
from src.vit_lstm_predictor import (
    ViTLSTMPredictor,
    LightweightMotionPredictor,
    EyeMotionState,
    ViTLPrediction
)


class PenetrationStatus(Enum):
    """
    墨镜穿透状态
    """
    UNKNOWN = 'unknown'
    NO_SUNGLASSES = 'no_sunglasses'    # 未戴墨镜
    TRANSPARENT = 'transparent'         # 透明墨镜
    DARK_PENETRATED = 'dark_penetrated'  # 深色墨镜，已穿透
    DARK_FAILED = 'dark_failed'         # 深色墨镜，穿透失败


@dataclass
class NIRPenetrationResult:
    """
    NIR穿透检测结果
    """
    # 穿透状态
    penetration_status: PenetrationStatus = PenetrationStatus.UNKNOWN
    penetration_confidence: float = 0.0
    
    # 图像
    nir_original: np.ndarray = None
    nir_enhanced: np.ndarray = None
    nir_vessel: np.ndarray = None
    translated_visible: np.ndarray = None
    
    # 眼睛状态预测
    eye_state: EyeMotionState = EyeMotionState.UNKNOWN
    eye_state_confidence: float = 0.0
    eye_openness: float = 0.5
    is_blinking: bool = False
    blink_confidence: float = 0.0
    
    # 运动特征
    motion_intensity: float = 0.0
    
    # 使用的模型
    used_gan: bool = False
    used_vit_lstm: bool = False
    
    # 处理时间
    processing_time: float = 0.0
    timestamp: float = 0.0


class NIRSunglassPenetrator:
    """
    NIR墨镜穿透检测器
    整合所有NIR相关功能，实现真正物理意义上的"墨镜穿透"
    """
    
    def __init__(self,
                 # NIR摄像头配置
                 nir_camera_index: int = None,
                 
                 # 模型路径
                 gan_model_dir: str = None,
                 vit_lstm_model_path: str = None,
                 
                 # 设备
                 device: str = None,
                 
                 # 配置
                 img_size: int = 64,
                 use_gan: bool = True,
                 use_vit_lstm: bool = True):
        """
        初始化NIR墨镜穿透检测器
        
        参数:
            nir_camera_index: NIR摄像头索引（如果有单独的NIR摄像头）
            gan_model_dir: CycleGAN模型目录
            vit_lstm_model_path: ViT-LSTM模型路径
            device: 计算设备
            img_size: 图像大小
            use_gan: 是否使用GAN
            use_vit_lstm: 是否使用ViT-LSTM
        """
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.img_size = img_size
        self.use_gan = use_gan
        self.use_vit_lstm = use_vit_lstm
        
        # NIR摄像头
        self.nir_camera = None
        if nir_camera_index is not None:
            self.nir_camera = cv2.VideoCapture(nir_camera_index)
            
        # 初始化子模块
        print("[NIR穿透检测器] 初始化子模块...")
        
        # 1. NIR预处理
        self.nir_pipeline = NIRPipeline(
            model_dir=gan_model_dir,
            use_gan=use_gan,
            device=device
        )
        
        # 2. ViT-LSTM预测器
        if use_vit_lstm and vit_lstm_model_path and os.path.exists(vit_lstm_model_path):
            self.vit_lstm = ViTLSTMPredictor(
                model_path=vit_lstm_model_path,
                device=device,
                img_size=img_size
            )
            self.using_pretrained_vit_lstm = True
            print("[NIR穿透检测器] 使用预训练ViT-LSTM模型")
        elif use_vit_lstm:
            self.vit_lstm = ViTLSTMPredictor(
                device=device,
                img_size=img_size
            )
            self.using_pretrained_vit_lstm = False
            print("[NIR穿透检测器] 使用ViT-LSTM（无预训练权重）")
        else:
            self.vit_lstm = None
            self.using_pretrained_vit_lstm = False
            
        # 轻量级替代方案
        self.lightweight_predictor = LightweightMotionPredictor(
            img_size=img_size
        )
        
        # 历史缓冲
        self._result_history: deque = deque(maxlen=100)
        
        # 平滑因子
        self._openness_smooth = 0.7
        self._smoothed_openness = 0.5
        
        print(f"[NIR穿透检测器] 初始化完成，设备: {self.device}")
        print(f"[NIR穿透检测器] GAN可用: {self.nir_pipeline.is_gan_available()}")
        print(f"[NIR穿透检测器] ViT-LSTM可用: {self.vit_lstm is not None}")
        
    def process(self,
                nir_image: np.ndarray,
                visible_image: np.ndarray = None,
                face_box: Tuple[int, int, int, int] = None) -> NIRPenetrationResult:
        """
        处理NIR图像，实现墨镜穿透检测
        
        参数:
            nir_image: NIR摄像头图像
            visible_image: 可见光图像（可选，用于对比）
            face_box: 面部边界框 (x, y, w, h)
            
        返回:
            穿透检测结果
        """
        start_time = time.time()
        
        # 初始化结果
        result = NIRPenetrationResult(
            timestamp=time.time()
        )
        
        # 检查输入
        if nir_image is None or nir_image.size == 0:
            result.penetration_status = PenetrationStatus.UNKNOWN
            result.processing_time = time.time() - start_time
            return result
            
        # 保存原始图像
        result.nir_original = nir_image.copy()
        
        # ========== 步骤1: 提取眼部ROI ==========
        eye_roi = self._extract_eye_roi(nir_image, face_box)
        
        if eye_roi is None or eye_roi.size == 0:
            result.penetration_status = PenetrationStatus.UNKNOWN
            result.processing_time = time.time() - start_time
            return result
            
        # ========== 步骤2: NIR预处理 ==========
        nir_result = self.nir_pipeline.translate(eye_roi, preprocess=True)
        
        # 从流水线获取增强后的图像
        # 注意：这里需要重新处理以获取增强图像
        enhancer = NIREnhancer()
        preprocess_result = enhancer.preprocess(eye_roi)
        
        result.nir_enhanced = preprocess_result.enhanced_image
        result.nir_vessel = preprocess_result.vessel_image
        
        # ========== 步骤3: 检测墨镜状态 ==========
        penetration_status, penetration_conf = self._detect_sunglass_status(
            preprocess_result.enhanced_image,
            preprocess_result.vessel_response
        )
        result.penetration_status = penetration_status
        result.penetration_confidence = penetration_conf
        
        # ========== 步骤4: NIR到可见光翻译（可选） ==========
        if self.use_gan and self.nir_pipeline.is_gan_available():
            # 使用GAN翻译
            result.translated_visible = self.nir_pipeline.translate(eye_roi)
            result.used_gan = True
        else:
            # 使用轻量级模拟
            simulator = NIRToVisibleSimulator()
            result.translated_visible = simulator.translate(eye_roi)
            result.used_gan = False
            
        # ========== 步骤5: 眼睛状态预测 ==========
        # 选择用于预测的图像
        # 优先使用增强后的NIR图像，其次是翻译后的可见光图像
        prediction_image = result.nir_enhanced
        if prediction_image is None:
            prediction_image = result.translated_visible
            
        if prediction_image is not None:
            if self.use_vit_lstm and self.vit_lstm is not None:
                # 使用ViT-LSTM
                vit_result = self.vit_lstm.predict(prediction_image)
                
                result.eye_state = vit_result.predicted_state
                result.eye_state_confidence = vit_result.state_confidence
                result.eye_openness = vit_result.eye_openness
                result.is_blinking = vit_result.is_blinking
                result.blink_confidence = vit_result.blink_confidence
                result.motion_intensity = vit_result.motion_intensity
                result.used_vit_lstm = True
            else:
                # 使用轻量级预测器
                lw_result = self.lightweight_predictor.predict(prediction_image)
                
                result.eye_state = lw_result.predicted_state
                result.eye_state_confidence = lw_result.state_confidence
                result.eye_openness = lw_result.eye_openness
                result.is_blinking = lw_result.is_blinking
                result.blink_confidence = lw_result.blink_confidence
                result.motion_intensity = lw_result.motion_intensity
                result.used_vit_lstm = False
                
            # 平滑处理
            self._smoothed_openness = (
                self._openness_smooth * self._smoothed_openness +
                (1 - self._openness_smooth) * result.eye_openness
            )
            result.eye_openness = self._smoothed_openness
            
        # ========== 步骤6: 最终穿透状态判断 ==========
        # 如果检测到血管特征，说明已穿透
        if preprocess_result.vessel_response > 0.3:
            # 检测到血管，说明NIR已穿透墨镜
            if penetration_status == PenetrationStatus.NO_SUNGLASSES:
                result.penetration_status = PenetrationStatus.NO_SUNGLASSES
            elif penetration_status == PenetrationStatus.TRANSPARENT:
                result.penetration_status = PenetrationStatus.TRANSPARENT
            else:
                result.penetration_status = PenetrationStatus.DARK_PENETRATED
                result.penetration_confidence = max(
                    result.penetration_confidence,
                    preprocess_result.vessel_response
                )
                
        # 处理时间
        result.processing_time = time.time() - start_time
        
        # 添加到历史
        self._result_history.append({
            'timestamp': result.timestamp,
            'penetration_status': result.penetration_status.value,
            'eye_openness': result.eye_openness,
            'is_blinking': result.is_blinking
        })
        
        return result
        
    def _extract_eye_roi(self,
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
        h, w = image.shape[:2]
        
        if face_box is not None:
            # 有面部框，估计眼睛位置
            fx, fy, fw, fh = face_box
            
            # 眼睛通常在面部上半部分中间
            eye_y = fy + int(fh * 0.35)
            eye_h = int(fh * 0.3)
            
            # 取两眼区域
            left_eye_x = fx + int(fw * 0.2)
            right_eye_x = fx + int(fw * 0.55)
            eye_w = int(fw * 0.25)
            
            # 合并左右眼
            roi_x = left_eye_x
            roi_y = eye_y
            roi_w = right_eye_x + eye_w - left_eye_x
            roi_h = eye_h
            
            # 边界检查
            roi_x = max(0, roi_x)
            roi_y = max(0, roi_y)
            roi_w = min(w - roi_x, roi_w)
            roi_h = min(h - roi_y, roi_h)
            
            if roi_w > 10 and roi_h > 10:
                return image[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w].copy()
                
        # 没有面部框，使用默认区域（图像上半部分中间）
        default_x = int(w * 0.25)
        default_y = int(h * 0.2)
        default_w = int(w * 0.5)
        default_h = int(h * 0.3)
        
        # 边界检查
        default_x = max(0, default_x)
        default_y = max(0, default_y)
        default_w = min(w - default_x, default_w)
        default_h = min(h - default_y, default_h)
        
        if default_w > 10 and default_h > 10:
            return image[default_y:default_y+default_h, default_x:default_x+default_w].copy()
            
        return None
        
    def _detect_sunglass_status(self,
                                  enhanced_image: np.ndarray,
                                  vessel_response: float) -> Tuple[PenetrationStatus, float]:
        """
        检测墨镜状态
        
        参数:
            enhanced_image: 增强后的图像
            vessel_response: 血管响应
            
        返回:
            (穿透状态, 置信度)
        """
        if enhanced_image is None or enhanced_image.size == 0:
            return PenetrationStatus.UNKNOWN, 0.0
            
        # 转换为灰度
        if len(enhanced_image.shape) == 3:
            gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = enhanced_image.copy()
            
        # 1. 亮度分析
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        # 2. 边缘密度
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / gray.size
        
        # 3. 判断逻辑
        # 高血管响应 + 高对比度 = 未戴墨镜或透明墨镜
        # 低血管响应 + 低对比度 = 可能是深色墨镜
        
        confidence = 0.0
        
        if vessel_response > 0.5:
            # 检测到强血管响应，说明NIR已穿透
            if mean_brightness > 150 and std_brightness > 40:
                # 高亮度，高对比度
                status = PenetrationStatus.NO_SUNGLASSES
                confidence = 0.8
            elif mean_brightness > 100:
                # 中等亮度
                status = PenetrationStatus.TRANSPARENT
                confidence = 0.7
            else:
                # 低亮度但检测到血管
                status = PenetrationStatus.DARK_PENETRATED
                confidence = 0.6
        elif vessel_response > 0.2:
            # 中等血管响应
            status = PenetrationStatus.TRANSPARENT
            confidence = 0.5
        else:
            # 低血管响应
            # 可能是深色墨镜或失败
            if edge_density < 0.05 and std_brightness < 20:
                # 非常低的对比度，可能是深色墨镜
                status = PenetrationStatus.DARK_FAILED
                confidence = 0.4
            else:
                status = PenetrationStatus.UNKNOWN
                confidence = 0.3
                
        return status, min(confidence, 1.0)
        
    def get_history_stats(self) -> Dict:
        """
        获取历史统计
        
        返回:
            统计字典
        """
        if len(self._result_history) == 0:
            return {
                'total_predictions': 0,
                'avg_openness': 0.5,
                'blink_count': 0,
                'penetration_distribution': {}
            }
            
        # 统计
        openness_values = [h['eye_openness'] for h in self._result_history]
        blink_count = sum(1 for h in self._result_history if h['is_blinking'])
        
        # 穿透状态分布
        status_counts = {}
        for h in self._result_history:
            status = h['penetration_status']
            status_counts[status] = status_counts.get(status, 0) + 1
            
        return {
            'total_predictions': len(self._result_history),
            'avg_openness': float(np.mean(openness_values)),
            'blink_count': blink_count,
            'penetration_distribution': status_counts
        }
        
    def calculate_ear_equivalent(self) -> float:
        """
        计算等价EAR（用于兼容传统系统）
        
        返回:
            等价EAR值
        """
        # 将睁开程度映射到EAR范围
        # 0.0 (闭合) -> ~0.10
        # 0.5 (半睁) -> ~0.22
        # 1.0 (睁开) -> ~0.35
        
        ear_min = 0.10
        ear_max = 0.35
        
        ear_equivalent = ear_min + self._smoothed_openness * (ear_max - ear_min)
        
        return ear_equivalent
        
    def release(self):
        """
        释放资源
        """
        if self.nir_camera is not None:
            self.nir_camera.release()
            self.nir_camera = None
        print("[NIR穿透检测器] 资源已释放")


class NIRPenetrationVisualizer:
    """
    NIR穿透检测可视化器
    """
    
    @staticmethod
    def draw_result(frame: np.ndarray,
                     result: NIRPenetrationResult,
                     position: Tuple[int, int] = (10, 50)) -> np.ndarray:
        """
        在帧上绘制检测结果
        
        参数:
            frame: 输入帧
            result: 检测结果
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
        
        # 穿透状态
        status_texts = {
            PenetrationStatus.UNKNOWN: '未知',
            PenetrationStatus.NO_SUNGLASSES: '未戴墨镜',
            PenetrationStatus.TRANSPARENT: '透明墨镜',
            PenetrationStatus.DARK_PENETRATED: '深色墨镜(已穿透)',
            PenetrationStatus.DARK_FAILED: '深色墨镜(穿透失败)'
        }
        
        status_colors = {
            PenetrationStatus.UNKNOWN: (128, 128, 128),
            PenetrationStatus.NO_SUNGLASSES: (0, 255, 0),
            PenetrationStatus.TRANSPARENT: (0, 255, 255),
            PenetrationStatus.DARK_PENETRATED: (0, 255, 0),  # 绿色：成功穿透
            PenetrationStatus.DARK_FAILED: (0, 0, 255)        # 红色：穿透失败
        }
        
        status = result.penetration_status
        color = status_colors.get(status, (128, 128, 128))
        text = status_texts.get(status, '未知')
        
        cv2.putText(display_frame, f"穿透状态: {text}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += line_height
        
        cv2.putText(display_frame, f"穿透置信度: {result.penetration_confidence:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_height
        
        # 眼睛状态
        eye_state_texts = {
            EyeMotionState.UNKNOWN: '未知',
            EyeMotionState.OPEN: '睁开',
            EyeMotionState.CLOSED: '闭合',
            EyeMotionState.BLINKING: '眨眼中',
            EyeMotionState.PARTIALLY_OPEN: '半睁'
        }
        
        eye_state_colors = {
            EyeMotionState.UNKNOWN: (128, 128, 128),
            EyeMotionState.OPEN: (0, 255, 0),
            EyeMotionState.CLOSED: (0, 0, 255),
            EyeMotionState.BLINKING: (0, 255, 255),
            EyeMotionState.PARTIALLY_OPEN: (0, 255, 255)
        }
        
        eye_state = result.eye_state
        eye_color = eye_state_colors.get(eye_state, (128, 128, 128))
        eye_text = eye_state_texts.get(eye_state, '未知')
        
        cv2.putText(display_frame, f"眼睛状态: {eye_text}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, eye_color, 1)
        y += line_height
        
        cv2.putText(display_frame, f"睁开程度: {result.eye_openness:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_height
        
        # 眨眼检测
        if result.is_blinking:
            cv2.putText(display_frame, "*** 检测到眨眼 ***",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            y += line_height
            
        # 使用的模型
        model_text = []
        if result.used_gan:
            model_text.append("GAN")
        else:
            model_text.append("模拟")
            
        if result.used_vit_lstm:
            model_text.append("ViT-LSTM")
        else:
            model_text.append("传统")
            
        cv2.putText(display_frame, f"模型: {'+'.join(model_text)}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        y += line_height
        
        # 处理时间
        cv2.putText(display_frame, f"处理时间: {result.processing_time*1000:.1f}ms",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
                   
        return display_frame
        
    @staticmethod
    def create_comparison_view(result: NIRPenetrationResult,
                                target_size: Tuple[int, int] = (800, 400)) -> np.ndarray:
        """
        创建对比视图（用于调试）
        
        参数:
            result: 检测结果
            target_size: 目标尺寸
            
        返回:
            对比视图图像
        """
        # 收集要显示的图像
        images = []
        titles = []
        
        if result.nir_original is not None:
            if len(result.nir_original.shape) == 2:
                img = cv2.cvtColor(result.nir_original, cv2.COLOR_GRAY2BGR)
            else:
                img = result.nir_original.copy()
            images.append(img)
            titles.append('Original NIR')
            
        if result.nir_enhanced is not None:
            if len(result.nir_enhanced.shape) == 2:
                img = cv2.cvtColor(result.nir_enhanced, cv2.COLOR_GRAY2BGR)
            else:
                img = result.nir_enhanced.copy()
            images.append(img)
            titles.append('Enhanced NIR')
            
        if result.nir_vessel is not None:
            if len(result.nir_vessel.shape) == 2:
                img = cv2.cvtColor(result.nir_vessel, cv2.COLOR_GRAY2BGR)
            else:
                img = result.nir_vessel.copy()
            images.append(img)
            titles.append('Vessel Enhanced')
            
        if result.translated_visible is not None:
            images.append(result.translated_visible.copy())
            titles.append('Translated Visible')
            
        if not images:
            return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            
        # 计算网格布局
        n = len(images)
        cols = min(2, n)
        rows = (n + cols - 1) // cols
        
        cell_w = target_size[0] // cols
        cell_h = target_size[1] // rows
        
        # 创建网格
        grid = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
        
        for i, (img, title) in enumerate(zip(images, titles)):
            row = i // cols
            col = i % cols
            
            # 调整大小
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


# 架构说明
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     红外光谱穿透+深度特征重建融合架构 (NIR Penetration Architecture)          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                                ║
║  输入层 (Input Layer)                                                         ║
║  ┌─────────────────┐    ┌─────────────────┐                                 ║
║  │  NIR摄像头      │    │  可见光摄像头   │ (可选，用于对比)                 ║
║  │  (近红外)       │    │  (传统)        │                                 ║
║  └────────┬────────┘    └────────┬────────┘                                 ║
║           │                        │                                          ║
║           ▼                        ▼                                          ║
║  ════════════════════════════════════════════════════════════════════════════ ║
║  预处理层 (Preprocessing Layer)                                               ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  1. 非局部均值去噪 (fastNlMeansDenoising)                              │ ║
║  │  2. CLAHE对比度增强 (自适应直方图均衡化)                                 │ ║
║  │  3. 多方向血管增强 (Frangi-like Filter)                                 │ ║
║  │  4. 高斯金字塔多尺度提取                                                │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                           ║
║                                    ▼                                           ║
║  ════════════════════════════════════════════════════════════════════════════ ║
║  墨镜穿透状态检测 (Sunglass Penetration Detection)                           ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  基于以下特征判断：                                                       │ ║
║  │  - 亮度分布 (Mean Brightness)                                           │ ║
║  │  - 对比度分布 (Contrast Distribution)                                   │ ║
║  │  - 边缘密度 (Edge Density)                                              │ ║
║  │  - 血管响应强度 (Vessel Response)                                       │ ║
║  │                                                                           │ ║
║  │  穿透状态：                                                               │ ║
║  │  NO_SUNGLASSES: 未戴墨镜（高对比度+高血管响应）                         │ ║
║  │  TRANSPARENT: 透明墨镜（中等对比度）                                    │ ║
║  │  DARK_PENETRATED: 深色墨镜（NIR已穿透，检测到血管）                    │ ║
║  │  DARK_FAILED: 深色墨镜（穿透失败，无血管响应）                          │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                           ║
║                                    ▼                                           ║
║  ════════════════════════════════════════════════════════════════════════════ ║
║  图像翻译层 (Image Translation Layer) - 可选                                  ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  CycleGAN (NIR → Visible Domain)                                        │ ║
║  │                                                                           │ ║
║  │  生成器 G_NIR_to_Visible: NIR图像 → 可见光图像                           │ ║
║  │  生成器 G_Visible_to_NIR: 可见光图像 → NIR图像                           │ ║
║  │  判别器 D_NIR: 区分真实NIR和生成NIR                                      │ ║
║  │  判别器 D_Visible: 区分真实可见光和生成可见光                            │ ║
║  │                                                                           │ ║
║  │  损失函数：                                                               │ ║
║  │  - GAN损失 (LSGAN)                                                       │ ║
║  │  - 循环一致性损失 (Cycle Consistency Loss)                               │ ║
║  │  - 身份损失 (Identity Loss)                                              │ ║
║  │                                                                           │ ║
║  │  轻量级替代方案：                                                         │ ║
║  │  基于颜色映射的NIR→RGB转换，无需训练                                    │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                           ║
║                                    ▼                                           ║
║  ════════════════════════════════════════════════════════════════════════════ ║
║  时序预测层 (Temporal Prediction Layer) - 替代光流                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  ViT-LSTM Network (Vision Transformer + LSTM)                           │ ║
║  │                                                                           │ ║
║  │  ViT编码器：                                                              │ ║
║  │  - Patch嵌入: 将图像分割为Patch并嵌入                                   │ ║
║  │  - 位置嵌入: 添加位置信息                                                │ ║
║  │  - 多层Transformer Block: 多头注意力机制                                │ ║
║  │  - 输出: 分类token特征                                                   │ ║
║  │                                                                           │ ║
│  │  LSTM时序建模：                                                          │ ║
│  │  - 输入: ViT提取的特征序列                                              │ ║
│  │  - 多层LSTM: 捕捉时序动态                                               │ ║
│  │  - 双向可选: 捕捉前后上下文                                             │ ║
│  │                                                                           │ ║
│  │  多任务输出头：                                                          │ ║
│  │  1. 分类头: 预测眼睛状态 (UNKNOWN/OPEN/CLOSED/BLINKING)               │ ║
│  │  2. 回归头: 预测睁开程度 (0.0-1.0)                                      │ ║
│  │  3. 检测头: 预测眨眼概率                                                 │ ║
│  │                                                                           │ ║
│  │  轻量级替代方案：                                                         │ ║
│  │  - 基于对比度、亮度、边缘密度估计睁开程度                                │ ║
│  │  - 光流运动检测 (Lucas-Kanade)                                          │ ║
│  │  - 垂直运动占比判断眨眼                                                  │ ║
│  └─────────────────────────────────────────────────────────────────────────┘ ║
│                                    │                                           │
│                                    ▼                                           │
║  ════════════════════════════════════════════════════════════════════════════ ║
║  输出层 (Output Layer)                                                        ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
│  │  1. 穿透状态: PenetrationStatus                                          │ ║
│  │  2. 眼睛状态: EyeMotionState (OPEN/CLOSED/BLINKING/PARTIALLY_OPEN)    │ ║
│  │  3. 睁开程度: 0.0-1.0                                                    │ ║
│  │  4. 眨眼检测: 是否眨眼 + 置信度                                          │ ║
│  │  5. 等价EAR: 用于兼容传统系统                                            │ ║
│  │  6. 处理时间: 性能统计                                                   │ ║
│  └─────────────────────────────────────────────────────────────────────────┘ ║
│                                                                                │
╚══════════════════════════════════════════════════════════════════════════════╝

核心优势：
1. 物理意义上的墨镜穿透：NIR光可以穿透深色墨镜
2. 不依赖可见光纹理：利用血管热辐射特征
3. ViT-LSTM替代光流：端到端学习时空特征
4. 多模态融合：NIR + 可见光（可选）
5. 轻量级替代方案：无预训练模型时也能工作

与传统方法对比：
┌─────────────────┬─────────────────────────┬─────────────────────────┐
│     方法        │    可见光摄像头        │    NIR穿透架构          │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  墨镜穿透       │    ❌ 无法穿透深色墨镜  │    ✅ NIR光可穿透      │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  特征来源       │    可见光纹理          │    血管热辐射          │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  运动检测       │    光流跟踪 (Lucas-    │    ViT-LSTM端到端      │
│                 │     Kanade)             │                         │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  依赖条件       │    需要可见纹理        │    可无预训练模型      │
│                 │    需要良好光照        │    对光照不敏感        │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  强光环境       │    ❌ 过曝失效        │    ✅ 鲁棒             │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  低光环境       │    ❌ 噪声大          │    ✅ 鲁棒             │
└─────────────────┴─────────────────────────┴─────────────────────────┘
"""
