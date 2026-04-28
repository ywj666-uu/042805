"""
增强版驾驶员疲劳监测系统
支持两种模式：
1. 规则驱动模式（传统硬编码阈值）
2. 数据驱动模式（使用训练好的LSTM/GRU模型）
"""

import cv2
import numpy as np
import time
import sys
import os
from typing import Optional, Dict, Tuple
import torch

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from config import Config
from src.deep_face_detector import DeepLearningFaceDetector, extract_features_from_detection
from src.temporal_feature_extractor import TemporalFeatureExtractor, extract_label_from_rules
from src.lstm_classifier import ModelManager, FATIGUE_LABELS, FATIGUE_COLORS, get_label_info
from src.eye_tracking import EyeTracker
from src.yawn_detection import YawnDetector
from src.head_pose import HeadPoseEstimator
from src.fatigue_classifier import RuleBasedFatigueClassifier, FatigueScoreCalculator
from src.alarm_system import AlarmSystem, VisualAlarmIndicator


class DeepLearningFatigueMonitor:
    """
    深度学习驱动的疲劳监测系统
    """
    
    # 模式枚举
    MODE_RULE_BASED = 'rule'
    MODE_DEEP_LEARNING = 'deep'
    MODE_HYBRID = 'hybrid'  # 混合模式，两者都运行
    
    def __init__(self,
                 config: Config = None,
                 mode: str = 'rule',
                 model_path: str = None,
                 model_name: str = None,
                 device: str = None):
        """
        初始化增强版疲劳监测系统
        
        参数:
            config: 配置对象
            mode: 运行模式 ('rule', 'deep', 'hybrid')
            model_path: 模型目录路径
            model_name: 模型名称（用于加载）
            device: 计算设备
        """
        self.config = config if config else Config()
        self.mode = mode.lower()
        self.model_path = model_path or self.config.MODEL_PATH
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"运行模式: {self.mode}")
        print(f"计算设备: {self.device}")
        
        # 1. 初始化人脸检测器（深度学习版本）
        print("正在初始化人脸检测器...")
        self.face_detector = DeepLearningFaceDetector(
            backend='mediapipe',  # 默认使用MediaPipe，可切换为'mtcnn'
            min_confidence=self.config.FACE_DETECTION_CONFIDENCE,
            device=self.device
        )
        
        # 2. 初始化传统检测模块（用于特征提取）
        print("正在初始化特征提取模块...")
        self.eye_tracker = EyeTracker(
            ear_threshold=self.config.EYE_AR_THRESHOLD,
            ear_consec_frames=self.config.EYE_AR_CONSEC_FRAMES,
            perclos_window_size=self.config.PERCLOS_WINDOW_SIZE
        )
        
        self.yawn_detector = YawnDetector(
            mouth_threshold=self.config.YAWN_THRESHOLD,
            yawn_consec_frames=self.config.YAWN_CONSEC_FRAMES,
            frequency_window=self.config.YAWN_FREQUENCY_WINDOW,
            frequency_threshold=self.config.YAWN_FREQUENCY_THRESHOLD
        )
        
        self.head_pose_estimator = HeadPoseEstimator(
            yaw_threshold=self.config.HEAD_POSE_THRESHOLD_YAW,
            pitch_threshold=self.config.HEAD_POSE_THRESHOLD_PITCH,
            consec_frames_threshold=self.config.HEAD_POSE_CONSEC_FRAMES,
            image_width=self.config.FRAME_WIDTH,
            image_height=self.config.FRAME_HEIGHT
        )
        
        # 3. 时序特征提取器（用于深度学习模型）
        self.temporal_extractor = TemporalFeatureExtractor(
            sequence_length=60,  # 与训练时一致
            feature_dim=16,
            step_size=30,
            normalize=True
        )
        
        # 4. 规则分类器（向后兼容）
        self.rule_classifier = RuleBasedFatigueClassifier(
            perclos_threshold=self.config.PERCLOS_THRESHOLD * 100,
            yawn_frequency_threshold=self.config.YAWN_FREQUENCY_THRESHOLD,
            head_pose_threshold=self.config.HEAD_POSE_THRESHOLD_YAW
        )
        
        self.fatigue_calculator = FatigueScoreCalculator()
        
        # 5. 深度学习模型（如果需要）
        self.deep_model = None
        self.model_manager = None
        self.model_normalization_stats = None
        
        if self.mode in [self.MODE_DEEP_LEARNING, self.MODE_HYBRID]:
            self._load_deep_model(model_name)
            
        # 6. 报警系统
        self.alarm_system = AlarmSystem(
            level1_duration=self.config.ALARM_LEVEL1_DURATION,
            level2_duration=self.config.ALARM_LEVEL2_DURATION,
            level3_duration=self.config.ALARM_LEVEL3_DURATION,
            enable_sound=True
        )
        
        self.visual_indicator = VisualAlarmIndicator()
        
        # 7. 视频捕获和状态
        self.video_capture = None
        self.is_running = False
        self.frame_count = 0
        self.start_time = None
        self.fps = 0.0
        
        # 8. 上一帧特征（用于计算变化率）
        self._prev_frame_features = None
        
        # 9. 深度学习预测缓存
        self._last_deep_prediction = None
        self._last_deep_probs = None
        self._deep_prediction_counter = 0
        self._deep_prediction_interval = 10  # 每10帧更新一次预测
        
    def _load_deep_model(self, model_name: str = None):
        """
        加载深度学习模型
        
        参数:
            model_name: 模型名称
        """
        print("正在加载深度学习模型...")
        
        self.model_manager = ModelManager(
            model_dir=self.model_path,
            device=self.device
        )
        
        # 尝试自动查找可用模型
        available_models = self.model_manager.get_available_models()
        
        if model_name is None and available_models:
            # 使用第一个可用模型
            model_name = available_models[0]
            print(f"找到可用模型: {model_name}")
        elif model_name is None:
            print("警告: 未找到训练好的模型")
            print("可以使用以下方式训练模型:")
            print("  python train.py --use_synthetic  # 使用合成数据测试")
            print("  python train.py --data_dir <数据目录>  # 使用真实数据")
            print("\n将降级到规则驱动模式...")
            self.mode = self.MODE_RULE_BASED
            return
            
        try:
            # 加载模型
            self.deep_model, extra_info = self.model_manager.load_model(model_name)
            self.deep_model.eval()
            
            # 加载归一化统计量
            self.model_normalization_stats = extra_info.get('normalization_stats')
            if self.model_normalization_stats:
                mean = self.model_normalization_stats.get('mean')
                std = self.model_normalization_stats.get('std')
                if mean is not None and std is not None:
                    self.temporal_extractor.set_normalization_stats(mean, std)
                    
            print(f"深度学习模型加载成功: {model_name}")
            
            # 打印模型信息
            if 'config' in extra_info:
                print(f"模型配置: {extra_info['config']}")
                
            if 'metrics' in extra_info:
                metrics = extra_info['metrics']
                if 'test_accuracy' in metrics:
                    print(f"测试准确率: {metrics['test_accuracy']:.4f}")
                    
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("将降级到规则驱动模式...")
            self.mode = self.MODE_RULE_BASED
            
    def start_video_capture(self, source=None):
        """
        启动视频捕获
        """
        if source is None:
            source = self.config.VIDEO_SOURCE
            
        self.video_capture = cv2.VideoCapture(source)
        
        self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.FRAME_WIDTH)
        self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.FRAME_HEIGHT)
        self.video_capture.set(cv2.CAP_PROP_FPS, self.config.FPS)
        
        if not self.video_capture.isOpened():
            raise RuntimeError("无法打开视频源")
            
        self.is_running = True
        self.start_time = time.time()
        self.frame_count = 0
        
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        处理单帧图像
        
        参数:
            frame: 输入图像帧
            
        返回:
            (处理后的图像帧, 状态信息字典)
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 1. 人脸检测
        detections = self.face_detector.detect(frame)
        
        if detections is None or len(detections) == 0:
            # 未检测到人脸
            display_frame = self._draw_no_face_warning(display_frame)
            return display_frame, {'face_detected': False}
            
        # 取第一个检测到的人脸
        detection = detections[0]
        landmarks_468 = self.face_detector.get_landmarks_468(detection)
        
        # 2. 提取特征
        # 转换为传统格式（用于eye_tracker等模块）
        traditional_landmarks = None
        if landmarks_468 is not None:
            # 转换为 (x, y, z) 元组列表，坐标为 0-1 比例
            traditional_landmarks = [(lm[0] / w, lm[1] / h, lm[2]) for lm in landmarks_468]
            
        # 3. 传统检测模块处理
        # 眼睛跟踪
        ear = 0.0
        perclos = 0.0
        is_long_closed = False
        
        if traditional_landmarks:
            ear = self.eye_tracker.calculate_average_ear(traditional_landmarks)
            is_long_closed, _ = self.eye_tracker.update_eye_status(ear)
            perclos = self.eye_tracker.get_perclos()
            
        # 哈欠检测
        mouth_ratio = 0.0
        yawn_frequency = 0.0
        total_yawns = 0
        is_currently_yawning = False
        
        if traditional_landmarks:
            mouth_ratio = self.yawn_detector.calculate_mouth_ratio(traditional_landmarks)
            _, _ = self.yawn_detector.update_yawn_status(mouth_ratio)
            yawn_frequency = self.yawn_detector.get_yawn_frequency()
            total_yawns = self.yawn_detector.get_total_yawn_count()
            is_currently_yawning = self.yawn_detector.is_yawning
            
        # 头部姿态估计
        head_pose = None
        is_abnormal_pose = False
        
        if traditional_landmarks:
            head_pose = self.head_pose_estimator.estimate_pose(traditional_landmarks)
            is_abnormal_pose, _ = self.head_pose_estimator.update_pose_status(head_pose)
            
        # 4. 时序特征提取（用于深度学习模型）
        frame_features = self.temporal_extractor.extract_frame_features(
            ear=ear,
            perclos=perclos,
            mouth_ratio=mouth_ratio,
            yawn_frequency=yawn_frequency,
            head_pose=head_pose,
            is_eye_closed=is_long_closed,
            is_yawning=is_currently_yawning,
            is_abnormal_pose=is_abnormal_pose,
            prev_features=self._prev_frame_features
        )
        
        self.temporal_extractor.add_frame_features(frame_features)
        self._prev_frame_features = frame_features.copy()
        
        # 5. 疲劳分类
        rule_class = 0
        rule_score = 0.0
        deep_class = 0
        deep_probs = None
        final_class = 0
        final_score = 0.0
        
        # 规则分类
        if self.mode in [self.MODE_RULE_BASED, self.MODE_HYBRID]:
            rule_class, rule_score, _ = self.rule_classifier.classify(
                perclos=perclos,
                yawn_frequency=yawn_frequency,
                head_pose=head_pose,
                is_eye_closed=is_long_closed,
                is_yawning=is_currently_yawning,
                is_abnormal_pose=is_abnormal_pose
            )
            rule_class, rule_score = self.fatigue_calculator.update_score(rule_class, rule_score)
            
        # 深度学习分类
        if self.mode in [self.MODE_DEEP_LEARNING, self.MODE_HYBRID]:
            # 每N帧更新一次预测，或当有新序列时
            if self._deep_prediction_counter >= self._deep_prediction_interval or \
               self._last_deep_prediction is None:
                   
                if self.temporal_extractor.is_sequence_ready() and self.deep_model is not None:
                    latest_sequence = self.temporal_extractor.get_latest_sequence()
                    
                    if latest_sequence is not None:
                        # 转换为张量并预测
                        sequence_tensor = self.temporal_extractor.to_tensor(
                            latest_sequence, self.device
                        )
                        
                        with torch.no_grad():
                            predictions, probs = self.deep_model.predict(
                                sequence_tensor, return_probs=True
                            )
                            
                        deep_class = int(predictions[0].cpu().numpy())
                        deep_probs = probs[0].cpu().numpy()
                        
                        self._last_deep_prediction = deep_class
                        self._last_deep_probs = deep_probs
                        self._deep_prediction_counter = 0
                else:
                    # 序列未准备好，使用规则或缓存
                    if self._last_deep_prediction is None:
                        # 使用规则作为初始值
                        self._last_deep_prediction = rule_class
                        self._last_deep_probs = np.eye(4)[rule_class]
                        
            else:
                # 使用缓存的预测
                deep_class = self._last_deep_prediction
                deep_probs = self._last_deep_probs
                self._deep_prediction_counter += 1
                
        # 确定最终分类
        if self.mode == self.MODE_RULE_BASED:
            final_class = rule_class
            final_score = rule_score
        elif self.mode == self.MODE_DEEP_LEARNING:
            final_class = deep_class
            # 从概率计算置信度作为分数
            if deep_probs is not None:
                final_score = float(deep_probs[final_class])
            else:
                final_score = 0.5
        else:  # hybrid
            # 混合模式：取两者的最大值
            final_class = max(rule_class, deep_class)
            final_score = max(rule_score, 
                             float(deep_probs[deep_class]) if deep_probs is not None else 0.5)
                             
        # 6. 报警系统
        alarm_level = self.rule_classifier.get_alarm_level(final_class)
        _, alarm_description = self.alarm_system.update_alarm_level(alarm_level)
        
        # 7. 绘制可视化结果
        display_frame = self._draw_results(
            display_frame,
            detection=detection,
            landmarks_468=landmarks_468,
            ear=ear,
            perclos=perclos,
            is_long_closed=is_long_closed,
            mouth_ratio=mouth_ratio,
            yawn_frequency=yawn_frequency,
            total_yawns=total_yawns,
            is_currently_yawning=is_currently_yawning,
            head_pose=head_pose,
            is_abnormal_pose=is_abnormal_pose,
            rule_class=rule_class,
            rule_score=rule_score,
            deep_class=deep_class,
            deep_probs=deep_probs,
            final_class=final_class,
            final_score=final_score,
            alarm_level=alarm_level
        )
        
        # 8. 计算FPS
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0:
            self.fps = self.frame_count / elapsed_time
            
        cv2.putText(display_frame, f"FPS: {self.fps:.1f} | Mode: {self.mode.upper()}",
                   (w - 250, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                   
        # 9. 收集状态信息
        state_info = {
            'face_detected': True,
            'mode': self.mode,
            'ear': ear,
            'perclos': perclos,
            'is_eye_closed': is_long_closed,
            'mouth_ratio': mouth_ratio,
            'yawn_frequency': yawn_frequency,
            'total_yawns': total_yawns,
            'is_yawning': is_currently_yawning,
            'head_pose': head_pose,
            'is_abnormal_pose': is_abnormal_pose,
            'rule_class': rule_class,
            'rule_score': rule_score,
            'deep_class': deep_class,
            'deep_probs': deep_probs.tolist() if deep_probs is not None else None,
            'final_class': final_class,
            'final_score': final_score,
            'alarm_level': alarm_level,
            'alarm_description': alarm_description,
            'fps': self.fps
        }
        
        return display_frame, state_info
    
    def _draw_results(self,
                      frame: np.ndarray,
                      detection: Dict,
                      landmarks_468: Optional[List],
                      ear: float,
                      perclos: float,
                      is_long_closed: bool,
                      mouth_ratio: float,
                      yawn_frequency: float,
                      total_yawns: int,
                      is_currently_yawning: bool,
                      head_pose: Optional[Dict],
                      is_abnormal_pose: bool,
                      rule_class: int,
                      rule_score: float,
                      deep_class: int,
                      deep_probs: Optional[np.ndarray],
                      final_class: int,
                      final_score: float,
                      alarm_level: int) -> np.ndarray:
        """
        绘制检测结果
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 1. 绘制人脸关键点
        if self.config.SHOW_LANDMARKS and landmarks_468:
            # 绘制眼睛（绿色）
            left_eye = self.face_detector.get_eye_landmarks(detection, 'left')
            right_eye = self.face_detector.get_eye_landmarks(detection, 'right')
            
            if left_eye:
                for (x, y, z) in left_eye:
                    cv2.circle(display_frame, (int(x), int(y)), 2, (0, 255, 0), -1)
            if right_eye:
                for (x, y, z) in right_eye:
                    cv2.circle(display_frame, (int(x), int(y)), 2, (0, 255, 0), -1)
                    
            # 绘制嘴巴（红色）
            mouth = self.face_detector.get_mouth_landmarks(detection)
            if mouth:
                for (x, y, z) in mouth:
                    cv2.circle(display_frame, (int(x), int(y)), 2, (0, 0, 255), -1)
                    
        # 2. 绘制眼睛信息
        y_pos = 30
        line_height = 25
        
        # 标题
        cv2.putText(display_frame, "=== Detection Results ===", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += line_height
        
        # 眼睛信息
        cv2.putText(display_frame, f"EAR: {ear:.3f} | PERCLOS: {perclos:.1f}%",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 
                   (0, 0, 255) if is_long_closed else (255, 255, 255), 2)
        y_pos += line_height
        
        # 哈欠信息
        yawn_color = (0, 0, 255) if is_currently_yawning else (255, 255, 255)
        cv2.putText(display_frame, f"Mouth: {mouth_ratio:.2f} | Yawns: {total_yawns} | Freq: {yawn_frequency:.1f}/min",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, yawn_color, 2)
        y_pos += line_height
        
        # 头部姿态
        if head_pose:
            pose_color = (0, 0, 255) if is_abnormal_pose else (255, 255, 255)
            cv2.putText(display_frame, 
                       f"Head: Yaw={head_pose['yaw']:.1f} Pitch={head_pose['pitch']:.1f} Roll={head_pose['roll']:.1f}",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pose_color, 2)
            y_pos += line_height
            
        # 3. 绘制分类结果
        y_pos += 10
        cv2.putText(display_frame, "=== Fatigue Classification ===",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += line_height
        
        if self.mode in [self.MODE_RULE_BASED, self.MODE_HYBRID]:
            rule_info = get_label_info(rule_class)
            cv2.putText(display_frame, 
                       f"Rule-Based: {rule_info['label']} (score: {rule_score:.2f})",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, rule_info['color'], 2)
            y_pos += line_height
            
        if self.mode in [self.MODE_DEEP_LEARNING, self.MODE_HYBRID]:
            deep_info = get_label_info(deep_class)
            prob_text = ""
            if deep_probs is not None:
                prob_text = f" (conf: {deep_probs[deep_class]:.2f})"
                
            cv2.putText(display_frame,
                       f"Deep Learning: {deep_info['label']}{prob_text}",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, deep_info['color'], 2)
            y_pos += line_height
            
        # 最终结果
        y_pos += 5
        final_info = get_label_info(final_class)
        
        # 背景框
        cv2.rectangle(display_frame, (8, y_pos - 18), (350, y_pos + 22),
                     (0, 0, 0), -1)
        cv2.rectangle(display_frame, (8, y_pos - 18), (350, y_pos + 22),
                     final_info['color'], 2)
                     
        cv2.putText(display_frame,
                   f"FINAL: {final_info['label']}",
                   (15, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.65, final_info['color'], 2)
        y_pos += 35
        
        # 4. 绘制报警状态
        alarm_color = (0, 255, 0) if alarm_level == 0 else (0, 0, 255)
        alarm_text = f"Alarm Level: {alarm_level}"
        if alarm_level > 0:
            alarm_text += f" - {self.alarm_system.LEVEL_DESCRIPTIONS.get(alarm_level, 'Unknown')}"
            
        cv2.putText(display_frame, alarm_text,
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, alarm_color, 2)
                   
        # 5. 右上角状态指示器
        indicator_size = 50
        indicator_x = w - indicator_size - 20
        indicator_y = 50
        
        if alarm_level == 0:
            color = (0, 255, 0)
            cv2.circle(display_frame, (indicator_x + indicator_size // 2, indicator_y + indicator_size // 2),
                      indicator_size // 2, color, -1)
            cv2.putText(display_frame, "OK",
                       (indicator_x + 8, indicator_y + 33),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        else:
            # 闪烁效果
            flash_color = self.visual_indicator.get_color(alarm_level)
            cv2.rectangle(display_frame, (indicator_x, indicator_y),
                         (indicator_x + indicator_size, indicator_y + indicator_size),
                         flash_color, -1)
            cv2.rectangle(display_frame, (indicator_x, indicator_y),
                         (indicator_x + indicator_size, indicator_y + indicator_size),
                         (255, 255, 255), 2)
            cv2.putText(display_frame, f"!{alarm_level}",
                       (indicator_x + 10, indicator_y + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                       
        return display_frame
    
    def _draw_no_face_warning(self, frame: np.ndarray) -> np.ndarray:
        """
        绘制未检测到人脸的警告
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.2, display_frame, 0.8, 0, display_frame)
        
        text = "No Face Detected!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.5
        thickness = 3
        
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (h + text_size[1]) // 2
        
        cv2.putText(display_frame, text, (text_x, text_y),
                   font, font_scale, (0, 0, 255), thickness)
                   
        return display_frame
    
    def run(self, source=None):
        """
        运行监测系统主循环
        """
        try:
            self.start_video_capture(source)
            
            print("=" * 60)
            print("增强版驾驶员疲劳监测系统已启动")
            print(f"运行模式: {self.mode.upper()}")
            print("=" * 60)
            print("\n操作说明:")
            print("  - 按 'q' 键退出程序")
            print("  - 按 'r' 键重置监测状态")
            print("  - 按 'm' 键切换运行模式 (rule/deep/hybrid)")
            print()
            
            mode_index = 0
            modes = [self.MODE_RULE_BASED, self.MODE_DEEP_LEARNING, self.MODE_HYBRID]
            
            while self.is_running:
                ret, frame = self.video_capture.read()
                
                if not ret:
                    print("无法读取视频帧")
                    break
                    
                processed_frame, state_info = self.process_frame(frame)
                
                cv2.imshow('Driver Fatigue Monitor (Enhanced)', processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("正在退出...")
                    self.is_running = False
                    break
                elif key == ord('r'):
                    self.reset()
                    print("状态已重置")
                elif key == ord('m'):
                    # 切换模式
                    mode_index = (mode_index + 1) % len(modes)
                    new_mode = modes[mode_index]
                    
                    if new_mode == self.MODE_DEEP_LEARNING and self.deep_model is None:
                        print("无法切换到深度学习模式：模型未加载")
                        mode_index = (mode_index - 1) % len(modes)
                    else:
                        self.mode = new_mode
                        print(f"已切换到模式: {self.mode.upper()}")
                        
        except Exception as e:
            print(f"运行时错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()
            
    def reset(self):
        """
        重置所有状态
        """
        self.eye_tracker.reset()
        self.yawn_detector.reset()
        self.head_pose_estimator.reset()
        self.temporal_extractor.reset()
        self.fatigue_calculator.reset()
        self.alarm_system.reset()
        self.visual_indicator.reset()
        
        self._prev_frame_features = None
        self._last_deep_prediction = None
        self._last_deep_probs = None
        self._deep_prediction_counter = 0
        
        self.frame_count = 0
        self.start_time = time.time()
        
    def stop(self):
        """
        停止监测系统
        """
        self.is_running = False
        
        if self.video_capture is not None:
            self.video_capture.release()
            
        self.alarm_system.stop_alarm()
        
        cv2.destroyAllWindows()
        
        if hasattr(self.face_detector, 'release'):
            self.face_detector.release()
            
        print("\n增强版疲劳监测系统已停止")
        
    def __del__(self):
        self.stop()


def main():
    """
    主函数
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='增强版驾驶员疲劳监测系统')
    parser.add_argument('--mode', type=str, default='rule',
                        choices=['rule', 'deep', 'hybrid'],
                        help='运行模式: rule(规则驱动), deep(深度学习), hybrid(混合)')
    parser.add_argument('--model_name', type=str, default=None,
                        help='模型名称（用于深度学习模式）')
    parser.add_argument('--model_dir', type=str, default='models',
                        help='模型目录')
    parser.add_argument('--device', type=str, default=None,
                        help='计算设备: cpu 或 cuda')
    parser.add_argument('--source', type=int, default=0,
                        help='视频源（默认0为摄像头）')
                        
    args = parser.parse_args()
    
    # 打印横幅
    banner = """
╔══════════════════════════════════════════════════════════════╗
║      增强版驾驶员疲劳监测系统                                  ║
║  Enhanced Driver Fatigue Monitoring System                    ║
╠══════════════════════════════════════════════════════════════╣
║  支持模式:                                                      ║
║  - rule: 规则驱动（传统硬编码阈值）                            ║
║  - deep: 数据驱动（训练好的LSTM/GRU模型）                     ║
║  - hybrid: 混合模式（两者结合，更鲁棒）                        ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)
    
    config = Config()
    
    # 创建监测器
    monitor = DeepLearningFatigueMonitor(
        config=config,
        mode=args.mode,
        model_path=args.model_dir,
        model_name=args.model_name,
        device=args.device
    )
    
    # 运行
    monitor.run(source=args.source)


if __name__ == "__main__":
    main()
