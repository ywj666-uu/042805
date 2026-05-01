"""
多光谱融合感知+环境自适应推理架构
Multi-Spectral Fusion Perception + Environment-Adaptive Inference Architecture

升级内容：
1. 前端：可见光-红外双流输入机制
2. 特征融合：Cross-Attention多光谱融合
3. 推理：环境感知门控动态调整阈值

解决长春昼夜温差大、光照变化剧烈导致的检测失效问题。
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque
import os
import time

# 导入子模块
from src.dual_spectral_input import (
    DualSpectralCameraManager,
    DualSpectralFrame,
    DualSpectralPreprocessor,
    DualSpectralAligner,
    IlluminationAnalyzer,
    IlluminationCondition,
    CameraType
)
from src.cross_attention_fusion import (
    CrossAttentionFusionNetwork,
    CrossAttentionFusionPredictor,
    FusionFeatures,
    DynamicFusionLayer
)
from src.environmental_gating import (
    EnvironmentalGating,
    EnvironmentalDecisionMaker,
    EnvironmentState,
    AdaptiveThresholds,
    IlluminationSensor,
    TimeOfDay
)
from src.nir_preprocessing import NIREnhancer, NIRPreprocessResult


class MultiSpectralStatus(Enum):
    """
    多光谱检测状态
    """
    UNKNOWN = 'unknown'
    SUCCESS = 'success'           # 检测成功
    FALLBACK_VISIBLE = 'fallback_visible'  # 回退到可见光
    FALLBACK_NIR = 'fallback_nir'          # 回退到NIR
    FALLBACK_TRADITIONAL = 'fallback_traditional'  # 回退到传统方法


@dataclass
class MultiSpectralResult:
    """
    多光谱检测结果
    """
    # 整体状态
    status: MultiSpectralStatus = MultiSpectralStatus.UNKNOWN
    confidence: float = 0.0
    
    # 环境状态
    environment: EnvironmentState = None
    thresholds: AdaptiveThresholds = None
    
    # 图像
    visible_frame: np.ndarray = None
    nir_frame: np.ndarray = None
    aligned_visible: np.ndarray = None
    aligned_nir: np.ndarray = None
    
    # 特征
    fusion_features: FusionFeatures = None
    
    # 眼睛状态
    eye_state: str = 'unknown'
    eye_state_confidence: float = 0.0
    eye_openness: float = 0.5
    is_blinking: bool = False
    blink_confidence: float = 0.0
    
    # 模态权重
    modality_weights: Tuple[float, float] = (0.5, 0.5)  # (可见光, NIR)
    
    # 疲劳状态
    fatigue_level: str = 'alert'
    fatigue_confidence: float = 0.0
    
    # 处理信息
    used_cross_attention: bool = False
    used_environmental_gating: bool = False
    processing_time: float = 0.0
    timestamp: float = 0.0


class MultiSpectralFatigueDetector:
    """
    多光谱疲劳检测器
    整合双流输入、Cross-Attention融合、环境感知门控
    """
    
    def __init__(self,
                 # 摄像头配置
                 visible_camera_index: int = 0,
                 nir_camera_index: int = 1,
                 frame_width: int = 640,
                 frame_height: int = 480,
                 
                 # 模型配置
                 img_size: int = 64,
                 use_cross_attention: bool = True,
                 use_environmental_gating: bool = True,
                 
                 # 传感器配置
                 sensor_type: str = 'simulated',
                 use_illumination_sensor: bool = True,
                 
                 # 模型路径
                 fusion_model_path: str = None,
                 
                 # 设备
                 device: str = None):
        """
        初始化多光谱疲劳检测器
        
        参数:
            visible_camera_index: 可见光摄像头索引
            nir_camera_index: NIR摄像头索引
            frame_width: 帧宽度
            frame_height: 帧高度
            img_size: 模型输入图像大小
            use_cross_attention: 是否使用Cross-Attention融合
            use_environmental_gating: 是否使用环境感知门控
            sensor_type: 传感器类型
            use_illumination_sensor: 是否使用光照传感器
            fusion_model_path: 融合模型路径
            device: 计算设备
        """
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.img_size = img_size
        self.use_cross_attention = use_cross_attention
        self.use_environmental_gating = use_environmental_gating
        
        # ========== 初始化子模块 ==========
        
        # 1. 双光谱摄像头管理器
        self.camera_manager = DualSpectralCameraManager(
            visible_camera_index=visible_camera_index,
            nir_camera_index=nir_camera_index,
            frame_width=frame_width,
            frame_height=frame_height
        )
        
        # 2. 图像对齐器
        self.aligner = DualSpectralAligner(method='homography')
        
        # 3. 预处理器
        self.preprocessor = DualSpectralPreprocessor(
            img_size=img_size,
            enhance_nir=True,
            enhance_visible_low_light=True
        )
        
        # 4. NIR增强器（备用）
        self.nir_enhancer = NIREnhancer()
        
        # 5. Cross-Attention融合预测器
        if use_cross_attention:
            self.fusion_predictor = CrossAttentionFusionPredictor(
                model_path=fusion_model_path,
                device=device,
                img_size=img_size
            )
        else:
            self.fusion_predictor = None
            
        # 6. 环境感知门控
        if use_environmental_gating:
            self.env_gating = EnvironmentalGating(
                use_illumination_sensor=use_illumination_sensor,
                sensor_type=sensor_type,
                device=device
            )
            self.decision_maker = EnvironmentalDecisionMaker(self.env_gating)
        else:
            self.env_gating = None
            self.decision_maker = None
            
        # ========== 状态管理 ==========
        
        # 历史缓冲
        self._frame_history: deque = deque(maxlen=100)
        self._result_history: deque = deque(maxlen=100)
        
        # 平滑参数
        self._openness_smooth = 0.7
        self._smoothed_openness = 0.5
        
        # PERCLOS计算
        self._perclos_window: deque = deque(maxlen=300)  # 300帧窗口
        self._yawn_count = 0
        self._head_pose_anomaly_frames = 0
        
        # 摄像头状态
        self._camera_opened = False
        
        print(f"[多光谱疲劳检测器] 初始化完成")
        print(f"[多光谱疲劳检测器] 设备: {self.device}")
        print(f"[多光谱疲劳检测器] Cross-Attention: {'启用' if use_cross_attention else '禁用'}")
        print(f"[多光谱疲劳检测器] 环境感知门控: {'启用' if use_environmental_gating else '禁用'}")
        
    def open_cameras(self) -> bool:
        """
        打开摄像头
        
        返回:
            是否成功
        """
        success = self.camera_manager.open()
        self._camera_opened = True
        return success
        
    def read_synced_frames(self) -> DualSpectralFrame:
        """
        读取同步帧对
        
        返回:
            双光谱帧对
        """
        return self.camera_manager.read_synced()
        
    def process(self,
                visible_image: np.ndarray = None,
                nir_image: np.ndarray = None,
                face_box: Tuple[int, int, int, int] = None,
                update_environment: bool = True) -> MultiSpectralResult:
        """
        处理图像
        
        参数:
            visible_image: 可见光图像（可选，如果不提供则从摄像头读取）
            nir_image: NIR图像（可选）
            face_box: 面部边界框（可选）
            update_environment: 是否更新环境状态
            
        返回:
            多光谱检测结果
        """
        start_time = time.time()
        
        # 初始化结果
        result = MultiSpectralResult(
            timestamp=time.time()
        )
        
        # ========== 步骤1: 获取图像 ==========
        if visible_image is None and nir_image is None:
            # 从摄像头读取
            if self._camera_opened:
                frame_pair = self.read_synced_frames()
                visible_image = frame_pair.visible_frame
                nir_image = frame_pair.nir_frame
                result.visible_frame = visible_image
                result.nir_frame = nir_frame
            else:
                result.status = MultiSpectralStatus.FALLBACK_TRADITIONAL
                result.processing_time = time.time() - start_time
                return result
                
        else:
            result.visible_frame = visible_image
            result.nir_frame = nir_image
            
        # ========== 步骤2: 更新环境状态 ==========
        if update_environment and self.env_gating is not None:
            env_state = self.env_gating.update_environment(
                visible_image=visible_image,
                nir_image=nir_image
            )
            result.environment = env_state
            
            # 计算自适应阈值
            thresholds = self.env_gating.compute_adaptive_thresholds(env_state)
            result.thresholds = thresholds
            result.modality_weights = (thresholds.modality_weight_visible, thresholds.modality_weight_nir)
            
        # ========== 步骤3: 提取眼部ROI ==========
        visible_roi = None
        nir_roi = None
        
        if visible_image is not None:
            visible_roi = self.preprocessor.extract_eye_roi(visible_image, face_box)
            
        if nir_image is not None:
            nir_roi = self.preprocessor.extract_eye_roi(nir_image, face_box)
            
        # ========== 步骤4: 图像对齐（如果两帧都有） ==========
        if visible_roi is not None and nir_roi is not None:
            # 对齐NIR到可见光
            aligned_nir_roi, _ = self.aligner.align(nir_roi, visible_roi)
            result.aligned_visible = visible_roi
            result.aligned_nir = aligned_nir_roi
        else:
            result.aligned_visible = visible_roi
            result.aligned_nir = nir_roi
            
        # ========== 步骤5: 特征融合与预测 ==========
        eye_openness = 0.5
        is_blinking = False
        blink_confidence = 0.0
        eye_state = 'unknown'
        eye_confidence = 0.0
        
        # 检查可用模态
        has_visible = visible_roi is not None and visible_roi.size > 0
        has_nir = nir_roi is not None and nir_roi.size > 0
        
        if self.use_cross_attention and self.fusion_predictor is not None and (has_visible or has_nir):
            # 使用Cross-Attention融合
            result.used_cross_attention = True
            
            # 预处理
            vis_tensor, nir_tensor = self.preprocessor.preprocess(
                visible_roi if has_visible else None,
                aligned_nir_roi if has_nir else nir_roi,
                illumination=result.environment.illumination if result.environment else IlluminationCondition.NORMAL
            )
            
            # 转换为numpy（如果需要）
            visible_for_pred = visible_roi if has_visible else None
            nir_for_pred = aligned_nir_roi if has_nir and aligned_nir_roi is not None else nir_roi
            
            # 获取光照条件
            illumination = IlluminationCondition.NORMAL
            if result.environment is not None:
                illumination = result.environment.illumination
                
            # 预测
            fusion_features = self.fusion_predictor.predict(
                visible_for_pred,
                nir_for_pred,
                illumination=illumination
            )
            result.fusion_features = fusion_features
            
            # 从融合特征获取结果
            # 这里简化处理，实际应该从模型输出获取
            eye_openness = self._estimate_openness_from_features(fusion_features)
            
            # 更新模态权重
            if fusion_features.fusion_weights:
                result.modality_weights = fusion_features.fusion_weights
                
            result.status = MultiSpectralStatus.SUCCESS
            result.confidence = 0.85
            
        else:
            # 回退到传统方法
            result.used_cross_attention = False
            result.status = MultiSpectralStatus.FALLBACK_TRADITIONAL
            
            # 使用传统方法估计
            eye_openness = self._estimate_openness_traditional(
                visible_roi if has_visible else nir_roi
            )
            
            result.confidence = 0.6
            
        # ========== 步骤6: 环境自适应决策 ==========
        if self.use_environmental_gating and self.decision_maker is not None:
            result.used_environmental_gating = True
            
            # 检测眨眼（简化）
            # 实际应该用更复杂的方法
            is_blinking = False  # 简化
            blink_confidence = 0.0
            
            # 决策眼睛状态
            eye_state, eye_confidence = self.decision_maker.decide_eye_state(
                eye_openness,
                is_blinking,
                blink_confidence
            )
            
        else:
            result.used_environmental_gating = False
            
            # 简单阈值判断
            if eye_openness < 0.3:
                eye_state = 'closed'
                eye_confidence = 1.0 - eye_openness / 0.3
            elif eye_openness > 0.6:
                eye_state = 'open'
                eye_confidence = (eye_openness - 0.6) / 0.4
            else:
                eye_state = 'partially_open'
                eye_confidence = 0.6
                
        # ========== 步骤7: 平滑处理 ==========
        self._smoothed_openness = (
            self._openness_smooth * self._smoothed_openness +
            (1 - self._openness_smooth) * eye_openness
        )
        
        # ========== 步骤8: PERCLOS和疲劳检测 ==========
        # 更新PERCLOS窗口
        is_closed = eye_state == 'closed' or self._smoothed_openness < 0.3
        self._perclos_window.append(1.0 if is_closed else 0.0)
        
        # 计算PERCLOS
        if len(self._perclos_window) >= 60:  # 至少有2秒数据
            perclos = sum(self._perclos_window) / len(self._perclos_window)
        else:
            perclos = 0.0
            
        # 疲劳决策（简化）
        if self.decision_maker is not None:
            fatigue_level, fatigue_confidence = self.decision_maker.decide_fatigue(
                perclos=perclos,
                yawn_count=self._yawn_count,
                head_pose_anomaly=self._head_pose_anomaly_frames > 30,
                eye_closed_duration=0.0  # 简化
            )
        else:
            if perclos > 0.3:
                fatigue_level = 'fatigued'
                fatigue_confidence = min(perclos, 1.0)
            else:
                fatigue_level = 'alert'
                fatigue_confidence = 1.0 - perclos
                
        # ========== 步骤9: 填充结果 ==========
        result.eye_state = eye_state
        result.eye_state_confidence = min(eye_confidence, 1.0)
        result.eye_openness = self._smoothed_openness
        result.is_blinking = is_blinking
        result.blink_confidence = blink_confidence
        result.fatigue_level = fatigue_level
        result.fatigue_confidence = min(fatigue_confidence, 1.0)
        result.processing_time = time.time() - start_time
        
        # 记录历史
        self._result_history.append({
            'timestamp': result.timestamp,
            'eye_state': eye_state,
            'openness': self._smoothed_openness,
            'fatigue_level': fatigue_level
        })
        
        return result
        
    def _estimate_openness_from_features(self,
                                          fusion_features: FusionFeatures) -> float:
        """
        从融合特征估计睁开程度
        
        参数:
            fusion_features: 融合特征
            
        返回:
            睁开程度 (0.0-1.0)
        """
        # 简化实现：基于特征的统计量
        # 实际应该从模型输出获取
        
        # 如果有融合特征
        if fusion_features.fused_features is not None:
            # 基于特征的L2范数
            feat_norm = float(torch.norm(fusion_features.fused_features).item())
            # 归一化到0-1范围（假设范数范围）
            openness = min(feat_norm / 10.0, 1.0)
            return max(0.1, min(0.9, openness))
            
        # 默认值
        return 0.5
        
    def _estimate_openness_traditional(self,
                                         roi_image: np.ndarray) -> float:
        """
        传统方法估计睁开程度
        
        参数:
            roi_image: ROI图像
            
        返回:
            睁开程度
        """
        if roi_image is None or roi_image.size == 0:
            return 0.5
            
        # 转换为灰度
        if len(roi_image.shape) == 3:
            gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_image.copy()
            
        # 基于对比度和边缘密度估计
        contrast = np.std(gray)
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / gray.size
        
        # 睁开的眼睛通常有更高的对比度和边缘密度
        openness = (
            min(contrast / 40.0, 1.0) * 0.5 +
            min(edge_density * 15.0, 1.0) * 0.5
        )
        
        return max(0.1, min(0.9, openness))
        
    def get_ear_equivalent(self) -> float:
        """
        计算等价EAR（兼容传统系统）
        
        返回:
            等价EAR值
        """
        # 映射睁开程度到EAR范围
        ear_min = 0.10
        ear_max = 0.35
        
        ear_equivalent = ear_min + self._smoothed_openness * (ear_max - ear_min)
        
        return ear_equivalent
        
    def get_stats(self) -> Dict:
        """
        获取统计信息
        
        返回:
            统计字典
        """
        stats = {
            'processed_frames': len(self._result_history),
            'smoothed_openness': self._smoothed_openness,
            'perclos_window_size': len(self._perclos_window)
        }
        
        # 环境统计
        if self.env_gating is not None:
            env_stats = self.env_gating.get_history_stats()
            stats['environment'] = env_stats
            
            # 当前阈值
            thresholds = self.env_gating.get_current_thresholds()
            stats['current_thresholds'] = {
                'openness_closed': thresholds.eye_openness_threshold_closed,
                'openness_open': thresholds.eye_openness_threshold_open,
                'modality_visible': thresholds.modality_weight_visible,
                'modality_nir': thresholds.modality_weight_nir,
                'adaptation_factor': thresholds.adaptation_factor
            }
            
        return stats
        
    def release(self):
        """
        释放资源
        """
        self.camera_manager.release()
        self._frame_history.clear()
        self._result_history.clear()
        self._perclos_window.clear()
        print("[多光谱疲劳检测器] 资源已释放")


class MultiSpectralVisualizer:
    """
    多光谱可视化器
    """
    
    @staticmethod
    def draw_result(frame: np.ndarray,
                     result: MultiSpectralResult,
                     position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        绘制检测结果
        
        参数:
            frame: 输入帧
            result: 检测结果
            position: 绘制位置
            
        返回:
            绘制后的帧
        """
        display_frame = frame.copy()
        x, y = position
        line_height = 18
        
        # 标题
        cv2.putText(display_frame, "【多光谱融合感知】",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += line_height + 5
        
        # 环境状态
        if result.environment is not None:
            env = result.environment
            
            # 光照条件
            illum_texts = {
                IlluminationCondition.DARK: '暗光',
                IlluminationCondition.LOW: '低光',
                IlluminationCondition.NORMAL: '正常',
                IlluminationCondition.BRIGHT: '明亮',
                IlluminationCondition.EXTREME: '强光',
                IlluminationCondition.UNKNOWN: '未知'
            }
            
            illum_colors = {
                IlluminationCondition.DARK: (100, 100, 255),
                IlluminationCondition.LOW: (150, 150, 255),
                IlluminationCondition.NORMAL: (0, 255, 0),
                IlluminationCondition.BRIGHT: (0, 255, 255),
                IlluminationCondition.EXTREME: (0, 100, 255),
                IlluminationCondition.UNKNOWN: (128, 128, 128)
            }
            
            illum = env.illumination
            illum_color = illum_colors.get(illum, (128, 128, 128))
            illum_text = illum_texts.get(illum, '未知')
            
            cv2.putText(display_frame, f"光照: {illum_text} ({env.illumination_score:.0%})",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, illum_color, 1)
            y += line_height
            
            # 时间段
            time_texts = {
                TimeOfDay.NIGHT: '夜间',
                TimeOfDay.DAWN: '黎明',
                TimeOfDay.MORNING: '上午',
                TimeOfDay.NOON: '中午',
                TimeOfDay.AFTERNOON: '下午',
                TimeOfDay.DUSK: '黄昏',
                TimeOfDay.EVENING: '晚间'
            }
            
            time_text = time_texts.get(env.time_of_day, '未知')
            cv2.putText(display_frame, f"时间: {time_text} ({env.hour}:00)",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y += line_height
            
        # 模态权重
        vis_weight, nir_weight = result.modality_weights
        cv2.putText(display_frame, f"模态: 可见{vis_weight:.0%} + NIR{nir_weight:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 255), 1)
        y += line_height
        
        # 自适应阈值（如果有）
        if result.thresholds is not None:
            th = result.thresholds
            cv2.putText(display_frame, f"适应因子: {th.adaptation_factor:.1f}x",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 255, 150), 1)
            y += line_height
            
        # 分隔线
        cv2.line(display_frame, (x, y-2), (x+200, y-2), (100, 100, 100), 1)
        y += line_height // 2
        
        # 眼睛状态
        state_colors = {
            'open': (0, 255, 0),
            'closed': (0, 0, 255),
            'partially_open': (0, 255, 255),
            'partially_closed': (0, 165, 255),
            'blinking': (255, 0, 255),
            'unknown': (128, 128, 128)
        }
        
        state_texts = {
            'open': '睁开',
            'closed': '闭合',
            'partially_open': '半睁',
            'partially_closed': '半闭',
            'blinking': '眨眼',
            'unknown': '未知'
        }
        
        eye_state = result.eye_state
        state_color = state_colors.get(eye_state, (128, 128, 128))
        state_text = state_texts.get(eye_state, '未知')
        
        cv2.putText(display_frame, f"眼睛: {state_text}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_color, 1)
        y += line_height
        
        cv2.putText(display_frame, f"睁开度: {result.eye_openness:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_height
        
        if result.is_blinking:
            cv2.putText(display_frame, "*** 眨眼 ***",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 2)
            y += line_height
            
        # 疲劳状态
        fatigue_colors = {
            'alert': (0, 255, 0),
            'mild_fatigue': (0, 255, 255),
            'moderate_fatigue': (0, 165, 255),
            'severe_fatigue': (0, 0, 255),
            'fatigued': (0, 0, 255)
        }
        
        fatigue_texts = {
            'alert': '清醒',
            'mild_fatigue': '轻度疲劳',
            'moderate_fatigue': '中度疲劳',
            'severe_fatigue': '重度疲劳',
            'fatigued': '疲劳'
        }
        
        fatigue_color = fatigue_colors.get(result.fatigue_level, (128, 128, 128))
        fatigue_text = fatigue_texts.get(result.fatigue_level, '未知')
        
        cv2.putText(display_frame, f"疲劳: {fatigue_text}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, fatigue_color, 2)
        y += line_height
        
        cv2.putText(display_frame, f"置信度: {result.fatigue_confidence:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        y += line_height
        
        # 处理信息
        cv2.putText(display_frame, f"融合: {'是' if result.used_cross_attention else '否'} | 门控: {'是' if result.used_environmental_gating else '否'}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        y += line_height
        
        cv2.putText(display_frame, f"耗时: {result.processing_time*1000:.1f}ms",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80, 80, 80), 1)
                   
        return display_frame
        
    @staticmethod
    def create_spectral_view(visible_image: np.ndarray = None,
                               nir_image: np.ndarray = None,
                               target_size: Tuple[int, int] = (800, 300)) -> np.ndarray:
        """
        创建双光谱对比视图
        
        参数:
            visible_image: 可见光图像
            nir_image: NIR图像
            target_size: 目标尺寸
            
        返回:
            对比视图
        """
        canvas = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
        
        if visible_image is None and nir_image is None:
            return canvas
            
        # 计算布局
        if visible_image is not None and nir_image is not None:
            # 两列布局
            half_w = target_size[0] // 2
            cell_h = target_size[1]
            
            # 可见光
            if len(visible_image.shape) == 2:
                vis_color = cv2.cvtColor(visible_image, cv2.COLOR_GRAY2BGR)
            else:
                vis_color = visible_image.copy()
            vis_resized = cv2.resize(vis_color, (half_w, cell_h))
            canvas[:, :half_w] = vis_resized
            
            # NIR
            if len(nir_image.shape) == 2:
                nir_color = cv2.cvtColor(nir_image, cv2.COLOR_GRAY2BGR)
            else:
                nir_color = nir_image.copy()
            nir_resized = cv2.resize(nir_color, (half_w, cell_h))
            canvas[:, half_w:] = nir_resized
            
            # 标签
            cv2.putText(canvas, "Visible Light", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(canvas, "NIR (Thermal)", (half_w + 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                       
        elif visible_image is not None:
            # 只有可见光
            if len(visible_image.shape) == 2:
                vis_color = cv2.cvtColor(visible_image, cv2.COLOR_GRAY2BGR)
            else:
                vis_color = visible_image.copy()
            canvas = cv2.resize(vis_color, (target_size[0], target_size[1]))
            cv2.putText(canvas, "Visible Light (Fallback)", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                       
        elif nir_image is not None:
            # 只有NIR
            if len(nir_image.shape) == 2:
                nir_color = cv2.cvtColor(nir_image, cv2.COLOR_GRAY2BGR)
            else:
                nir_color = nir_image.copy()
            canvas = cv2.resize(nir_color, (target_size[0], target_size[1]))
            cv2.putText(canvas, "NIR (Fallback)", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                       
        return canvas


# 架构说明
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     多光谱融合感知+环境自适应推理架构                                          ║
║     Multi-Spectral Fusion Perception + Environment-Adaptive Inference        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                                ║
║  输入层 (Dual-Spectral Input Layer)                                           ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  可见光摄像头                                                             │ ║
║  │    - 捕捉纹理细节                                                        │ ║
║  │    - 暗光下有效（低光增强后）                                            │ ║
║  │    - 输出: 640x480 RGB图像                                              │ ║
║  └─────────────────────────────┬───────────────────────────────────────────┘ ║
║                                │                                              ║
║  ┌─────────────────────────────┴───────────────────────────────────────────┐ ║
║  │  NIR近红外摄像头                                                           │ ║
║  │    - 捕捉血管热辐射特征                                                    │ ║
║  │    - 可穿透深色墨镜                                                        │ ║
║  │    - 强光下有效                                                            │ ║
║  │    - 输出: 640x480灰度图像                                                │ ║
║  └─────────────────────────────┬───────────────────────────────────────────┘ ║
║                                │                                              ║
║  ════════════════════════════════════════════════════════════════════════════ ║
║  同步与对齐层 (Synchronization & Alignment Layer)                             ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  DualSpectralCameraManager: 同步捕获帧对                                  │ ║
║  │  DualSpectralAligner: 单应性对齐 (ORB特征匹配 + RANSAC)                 │ ║
║  │  输出: 对齐后的可见光-NIR图像对                                            │ ║
║  └─────────────────────────────┬───────────────────────────────────────────┘ ║
║                                │                                              ║
║  ════════════════════════════════════════════════════════════════════════════ ║
║  环境感知层 (Environment Sensing Layer)                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  IlluminationSensor: 光照强度采集 (lux)                                  │ ║
║  │    - 支持硬件传感器 (BH1750, TSL2561)                                    │ ║
║  │    - 支持摄像头图像估计                                                    │ ║
║  │    - 支持模拟传感器（根据时间模拟）                                        │ ║
║  │                                                                           │ ║
║  │  IlluminationAnalyzer: 光照条件分析                                       │ ║
║  │    - DARK (<50 lux): 夜间                                                 │ ║
║  │    - LOW (50-500 lux): 低光                                              │ ║
║  │    - NORMAL (500-5000 lux): 正常                                         │ ║
║  │    - BRIGHT (5000-50000 lux): 明亮                                       │ ║
║  │    - EXTREME (>50000 lux): 极端强光                                      │ ║
║  │                                                                           │ ║
│  │  时间段分析 (TimeOfDay):                                                  │ ║
│  │    - NIGHT (00:00-06:00): 夜间驾驶，更疲劳敏感                           │ ║
│  │    - DAWN (06:00-08:00): 黎明，过渡时期                                 │ ║
│  │    - MORNING (08:00-12:00): 上午                                        │ ║
│  │    - NOON (12:00-14:00): 中午，强光                                      │ ║
│  │    - AFTERNOON (14:00-18:00): 下午                                      │ ║
│  │    - DUSK (18:00-20:00): 黄昏，过渡时期                                 │ ║
│  │    - EVENING (20:00-00:00): 晚间，疲劳敏感                               │ ║
│  └─────────────────────────────┬───────────────────────────────────────────┘ ║
│                                │                                              ║
│  ════════════════════════════════════════════════════════════════════════════ ║
│  预处理层 (Preprocessing Layer)                                                ║
│  ┌─────────────────────────────────────────────────────────────────────────┐ ║
│  │  可见光预处理:                                                             │ ║
│  │    - 低光增强: 伽马校正 + CLAHE                                          │ ║
│  │    - 灰度转换                                                             │ ║
│  │    - 尺寸调整到 64x64                                                     │ ║
│  │    - 归一化到 [-1, 1]                                                     │ ║
│  │                                                                           │ ║
│  │  NIR预处理:                                                               │ ║
│  │    - 非局部均值去噪                                                       │ ║
│  │    - CLAHE对比度增强                                                      │ ║
│  │    - 多方向血管增强 (Frangi-like)                                         │ ║
│  │    - 尺寸调整到 64x64                                                     │ ║
│  │    - 归一化到 [-1, 1]                                                     │ ║
│  └─────────────────────────────┬───────────────────────────────────────────┘ ║
│                                │                                              ║
│  ════════════════════════════════════════════════════════════════════════════ ║
│  Cross-Attention融合层 (Cross-Attention Fusion Layer)                        ║
│  ┌─────────────────────────────────────────────────────────────────────────┐ ║
│  │  DualStreamViT: 双流Vision Transformer                                   │ ║
│  │    - 共享Patch嵌入和位置嵌入                                              │ ║
│  │    - 前2层: 仅自注意力（模态特定编码）                                    │ ║
│  │    - 后2层: Cross-Attention Transformer Block                            │ ║
│  │                                                                           │ ║
│  │  CrossAttentionTransformerBlock:                                          │ ║
│  │    1. 自注意力: 处理自身模态                                              │ ║
│  │    2. 交叉注意力: 关注另一模态                                            │ ║
│  │       - Query来自当前模态                                                 │ ║
│  │       - Key/Value来自另一模态                                             │ ║
│  │    3. MLP: 特征变换                                                       │ ║
│  │                                                                           │ ║
│  │  DynamicFusionLayer: 动态融合层                                          │ ║
│  │    - 基础权重映射（基于光照条件）:                                        │ ║
│  │      * DARK: 可见光70% + NIR30%                                         │ ║
│  │      * LOW: 可见光60% + NIR40%                                           │ ║
│  │      * NORMAL: 各50%                                                      │ ║
│  │      * BRIGHT: 可见光30% + NIR70%                                        │ ║
│  │      * EXTREME: 可见光10% + NIR90%                                       │ ║
│  │    - 可学习融合门控（可选）: 基于特征微调权重                             │ ║
│  └─────────────────────────────┬───────────────────────────────────────────┘ ║
│                                │                                              ║
│  ════════════════════════════════════════════════════════════════════════════ ║
│  环境感知门控层 (Environmental Gating Layer)                                  ║
│  ┌─────────────────────────────────────────────────────────────────────────┐ ║
│  │  动态阈值调整: 根据环境条件自适应调整                                      │ ║
│  │                                                                           │ ║
│  │  暗光(DARK)环境:                                                          │ ║
│  │    - 闭合阈值: 0.30 → 0.25 (降低)                                        │ ║
│  │    - 睁开阈值: 0.60 → 0.55 (降低)                                        │ ║
│  │    - 眨眼置信度: 0.5 → 0.6 (提高)                                        │ ║
│  │    - 模态权重: 可见光70% + NIR30%                                        │ ║
│  │    - 适应因子: 1.0 → 0.8 (降低灵敏度)                                    │ ║
│  │    - 原因: 人眼半睁适应黑暗，图像噪声大                                   │ ║
│  │                                                                           │ ║
│  │  明亮(BRIGHT)环境:                                                        │ ║
│  │    - 闭合阈值: 0.30 → 0.35 (提高)                                        │ ║
│  │    - 睁开阈值: 0.60 → 0.65 (提高)                                        │ ║
│  │    - 眨眼置信度: 0.5 → 0.45 (降低)                                       │ ║
│  │    - 模态权重: 可见光30% + NIR70%                                        │ ║
│  │    - 适应因子: 1.0 → 1.1 (提高灵敏度)                                    │ ║
│  │    - 原因: 阳光刺眼可能眯眼，强光下频繁眨眼                               │ ║
│  │                                                                           │ ║
│  │  极端强光(EXTREME)环境:                                                   │ ║
│  │    - 闭合阈值: 0.30 → 0.40 (显著提高)                                    │ ║
│  │    - 睁开阈值: 0.60 → 0.70 (显著提高)                                    │ ║
│  │    - 眨眼置信度: 0.5 → 0.40 (降低)                                       │ ║
│  │    - 模态权重: 可见光10% + NIR90% (几乎完全依赖NIR)                     │ ║
│  │    - 适应因子: 1.0 → 1.2 (显著提高灵敏度)                                │ ║
│  │    - 原因: 可见光过曝失效，NIR是唯一可靠来源                              │ ║
│  │                                                                           │ ║
│  │  时间段调整:                                                              │ ║
│  │    - 夜间(20:00-06:00): 疲劳阈值降低，更敏感                             │ ║
│  │      PERCLOS阈值: 0.3 → 0.25                                             │ ║
│  │      疲劳分数阈值: 2.0 → 1.5                                              │ ║
│  │    - 黎明/黄昏: 过渡时期，阈值微调                                        │ ║
│  └─────────────────────────────┬───────────────────────────────────────────┘ ║
│                                │                                              ║
│  ════════════════════════════════════════════════════════════════════════════ ║
│  决策层 (Decision Layer)                                                       ║
│  ┌─────────────────────────────────────────────────────────────────────────┐ ║
│  │  EnvironmentalDecisionMaker: 环境感知决策器                               │ ║
│  │                                                                           │ ║
│  │  眼睛状态决策:                                                            │ ║
│  │    - 眨眼优先: 高置信度眨眼直接判定                                       │ ║
│  │    - 睁开程度判断: 使用自适应阈值                                         │ ║
│  │    - 输出: open/closed/partially_open/blinking                           │ ║
│  │                                                                           │ ║
│  │  疲劳状态决策:                                                            │ ║
│  │    - PERCLOS贡献: 40%                                                     │ ║
│  │    - 哈欠计数贡献: 10-20%                                                 │ ║
│  │    - 头部姿态贡献: 20%                                                    │ ║
│  │    - 闭眼持续时间贡献: 20%                                                │ ║
│  │    - 应用环境适应因子                                                      │ ║
│  │                                                                           │ ║
│  │  疲劳等级:                                                                │ ║
│  │    - alert (<0.2): 清醒                                                  │ ║
│  │    - mild_fatigue (0.2-0.5): 轻度疲劳                                   │ ║
│  │    - moderate_fatigue (0.5-0.8): 中度疲劳                                │ ║
│  │    - severe_fatigue (>0.8): 重度疲劳                                     │ ║
│  └─────────────────────────────┬───────────────────────────────────────────┘ ║
│                                │                                              ║
│  ════════════════════════════════════════════════════════════════════════════ ║
│  输出层 (Output Layer)                                                         ║
│  ┌─────────────────────────────────────────────────────────────────────────┐ ║
│  │  眼睛状态: open/closed/partially_open/blinking                           │ ║
│  │  睁开程度: 0.0-1.0                                                        │ ║
│  │  等价EAR: 0.10-0.35 (兼容传统系统)                                        │ ║
│  │  疲劳等级: alert/mild/moderate/severe                                     │ ║
│  │  模态权重: (可见光权重, NIR权重)                                          │ ║
│  │  环境状态: 光照条件、时间段                                                │ ║
│  │  自适应阈值: 当前使用的阈值                                                │ ║
│  │  处理时间: 毫秒级                                                          │ ║
│  └─────────────────────────────────────────────────────────────────────────┘ ║
│                                                                                │
╚══════════════════════════════════════════════════════════════════════════════╝

与之前架构对比：
┌─────────────────────────┬─────────────────────────────┬─────────────────────────────┐
│        维度             │       原NIR穿透架构         │     新多光谱融合架构         │
├─────────────────────────┼─────────────────────────────┼─────────────────────────────┤
│  输入机制               │  单NIR摄像头为主            │  可见光+NIR双流同步输入      │
│                         │  无对齐机制                 │  单应性对齐 (ORB+RANSAC)    │
├─────────────────────────┼─────────────────────────────┼─────────────────────────────┤
│  特征融合               │  简单加权融合               │  Cross-Attention深度融合     │
│                         │  固定权重                   │  动态权重(光照+可学习)       │
│                         │  无跨模态交互               │  Query-Key注意力交互         │
├─────────────────────────┼─────────────────────────────┼─────────────────────────────┤
│  环境适应               │  基础光照估计               │  完整环境感知门控            │
│                         │  静态阈值                   │  动态阈值调整                │
│                         │  无时间段感知               │  时间段疲劳敏感性调整        │
│                         │  无传感器接口               │  硬件/模拟/图像传感器        │
├─────────────────────────┼─────────────────────────────┼─────────────────────────────┤
│  光照鲁棒性             │  强光: NIR有效              │  全光照范围自适应            │
│                         │  暗光: 失效                 │  暗光: 可见光增强+低阈值     │
│                         │  无平滑过渡                 │  平滑过渡+指数移动平均       │
├─────────────────────────┼─────────────────────────────┼─────────────────────────────┤
│  墨镜穿透               │  NIR物理穿透                │  NIR物理穿透 + 可见光备份    │
│                         │  单模态依赖                 │  双模态互补                  │
├─────────────────────────┼─────────────────────────────┼─────────────────────────────┤
│  决策机制               │  静态阈值判断               │  环境感知决策器              │
│                         │  无疲劳融合                 │  多维度疲劳评分              │
│                         │  无平滑                     │  多尺度平滑                  │
└─────────────────────────┴─────────────────────────────┴─────────────────────────────┘

解决长春特殊环境问题：
1. 昼夜温差大 → 时间段感知 + 疲劳阈值动态调整
2. 光照变化剧烈 → Cross-Attention双模态融合 + 动态权重
3. 强光过曝 → NIR模态权重提升 + 阈值提高
4. 低光噪声 → 可见光增强 + 阈值降低 + 置信度要求提高
5. 夜间驾驶疲劳 → 夜间时间段疲劳敏感性提升
"""
