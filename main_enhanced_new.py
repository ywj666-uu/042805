"""
增强版驾驶员疲劳监测系统
整合所有新功能：
1. 冻雨/冰雪路面驾驶风险自适应（长春冬季特供）
2. 光流辅助的墨镜穿透检测
3. 基于呼吸频率的生命体征监测
4. 方言/本地化语音交互指令（东北话模式）
5. 基于驾驶风格的个性化疲劳模型
"""

import cv2
import numpy as np
import time
import sys
import os
import threading
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from collections import deque

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

# 导入现有模块
from src import Config
from src.face_detection import FaceDetector
from src.eye_tracking import EyeTracker
from src.yawn_detection import YawnDetector
from src.head_pose import HeadPoseEstimator
from src.alarm_system import AlarmSystem, VisualAlarmIndicator

# 导入新功能模块
from src.adaptive_risk_manager import (
    AdaptiveRiskManager,
    RoadConditionVisualizer,
    RoadCondition,
    WeatherCondition
)
from src.sunglass_penetration_detector import (
    SunglassPenetrationDetector,
    SunglassVisualizer,
    SunglassStatus,
    EyeStatus
)
from src.respiration_monitor import (
    VitalSignsMonitor,
    RespirationVisualizer,
    RespiratoryStatus
)
from src.northeast_voice_interaction import (
    VoiceInteractionManager,
    VoiceCommand,
    NortheastDialectProcessor
)
from src.personalized_fatigue_model import (
    PersonalizedFatigueDetector,
    DriverProfileManager,
    DriverBehavior
)


@dataclass
class IntegratedSystemStatus:
    """
    集成系统状态
    """
    # 基础检测
    face_detected: bool = False
    eye_ar_left: float = 0.0
    eye_ar_right: float = 0.0
    perclos: float = 0.0
    is_yawning: bool = False
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    
    # 疲劳等级
    fatigue_level: int = 0
    fatigue_confidence: float = 0.0
    fatigue_reason: str = ""
    
    # 风险自适应
    road_condition: str = "dry"
    weather_condition: str = "clear"
    risk_level: int = 0
    risk_multiplier: float = 1.0
    current_thresholds: Dict = None
    
    # 墨镜穿透
    sunglass_status: str = "unknown"
    eye_status: str = "unknown"
    eye_openness: float = 0.5
    sunglass_confidence: float = 0.0
    
    # 呼吸监测
    respiratory_rate: float = 16.0
    respiratory_status: str = "normal"
    is_inhaling: bool = False
    is_exhaling: bool = False
    respiration_alarm: int = 0
    
    # 个性化模型
    driver_id: str = "default"
    adaptation_score: float = 0.0
    behavior_type: str = "normal"
    personalized_thresholds: Dict = None
    
    # 系统状态
    frame_count: int = 0
    fps: float = 0.0
    is_running: bool = True


class EnhancedFatigueMonitor:
    """
    增强版疲劳监测系统
    整合所有新功能
    """
    
    def __init__(self,
                 video_source: int = 0,
                 driver_id: str = "default",
                 use_voice: bool = True,
                 use_risk_adaptation: bool = True,
                 use_sunglass_detection: bool = True,
                 use_respiration: bool = True,
                 use_personalization: bool = True,
                 city: str = "长春"):
        """
        初始化增强版监测系统
        
        参数:
            video_source: 视频源
            driver_id: 驾驶员ID
            use_voice: 是否使用语音交互
            use_risk_adaptation: 是否使用风险自适应
            use_sunglass_detection: 是否使用墨镜穿透检测
            use_respiration: 是否使用呼吸监测
            use_personalization: 是否使用个性化模型
            city: 城市（用于风险自适应）
        """
        # 功能开关
        self.use_voice = use_voice
        self.use_risk_adaptation = use_risk_adaptation
        self.use_sunglass_detection = use_sunglass_detection
        self.use_respiration = use_respiration
        self.use_personalization = use_personalization
        
        # 系统状态
        self.status = IntegratedSystemStatus()
        self.status.driver_id = driver_id
        
        # 视频捕获
        self.video_source = video_source
        self.cap = None
        
        # 基础检测模块
        self.face_detector = FaceDetector(
            min_detection_confidence=Config.FACE_DETECTION_CONFIDENCE
        )
        self.eye_tracker = EyeTracker(
            ear_threshold=Config.EYE_AR_THRESHOLD,
            consecutive_frames=Config.EYE_AR_CONSEC_FRAMES
        )
        self.yawn_detector = YawnDetector(
            yawn_threshold=Config.YAWN_THRESHOLD,
            consecutive_frames=Config.YAWN_CONSEC_FRAMES
        )
        self.head_pose_estimator = HeadPoseEstimator()
        
        # 报警系统
        self.alarm_system = AlarmSystem(enable_sound=True)
        self.visual_indicator = VisualAlarmIndicator()
        
        # ========== 新功能模块 ==========
        
        # 1. 风险自适应
        if self.use_risk_adaptation:
            self.risk_manager = AdaptiveRiskManager(city=city)
            self.risk_visualizer = RoadConditionVisualizer(self.risk_manager)
            self.risk_manager.start()
            
            # 注册回调
            self.risk_manager.on_threshold_change(self._on_threshold_change)
            self.risk_manager.on_risk_change(self._on_risk_change)
            
        # 2. 墨镜穿透检测
        if self.use_sunglass_detection:
            self.sunglass_detector = SunglassPenetrationDetector(
                use_optical_flow=True,
                use_enhancement=True
            )
            self.sunglass_visualizer = SunglassVisualizer()
            self._prev_gray = None
            
        # 3. 呼吸监测
        if self.use_respiration:
            self.respiration_monitor = VitalSignsMonitor(
                sampling_rate=30.0,
                use_motion_magnification=True
            )
            self.respiration_visualizer = RespirationVisualizer()
            
        # 4. 语音交互
        if self.use_voice:
            self.voice_manager = VoiceInteractionManager(
                use_northeast_dialect=True,
                wake_word_enabled=True,
                debug_mode=True  # 使用调试模式（文本模拟）
            )
            self._setup_voice_callbacks()
            
        # 5. 个性化模型
        if self.use_personalization:
            self.profile_manager = DriverProfileManager()
            self.personalized_detector = PersonalizedFatigueDetector(
                self.profile_manager,
                driver_id
            )
            
        # 性能统计
        self._frame_count = 0
        self._start_time = time.time()
        self._fps_history = deque(maxlen=30)
        
        # 锁
        self._lock = threading.Lock()
        
        print("\n" + "=" * 60)
        print("          增强版驾驶员疲劳监测系统")
        print("=" * 60)
        print(f"驾驶员ID: {driver_id}")
        print(f"城市: {city}")
        print("\n启用功能:")
        if use_risk_adaptation:
            print("  ✓ 冻雨/冰雪路面风险自适应")
        if use_sunglass_detection:
            print("  ✓ 光流辅助墨镜穿透检测")
        if use_respiration:
            print("  ✓ 呼吸频率生命体征监测")
        if use_voice:
            print("  ✓ 东北话语音交互指令")
        if use_personalization:
            print("  ✓ 驾驶风格个性化疲劳模型")
        print("=" * 60)
        
    def _setup_voice_callbacks(self):
        """
        设置语音回调
        """
        if not self.use_voice:
            return
            
        # 查询状态
        def on_query_status(cmd, result, extra):
            status_text = f"当前疲劳等级{self.status.fatigue_level}，"
            if self.use_risk_adaptation:
                env = self.risk_manager.get_environment()
                status_text += f"路面状况{env.road_condition.value}"
            return {'status': status_text}
            
        # 开始监测
        def on_start(cmd, result, extra):
            self.status.is_running = True
            return {}
            
        # 停止监测
        def on_stop(cmd, result, extra):
            self.status.is_running = False
            return {}
            
        # 静音
        def on_mute(cmd, result, extra):
            self.alarm_system.stop_alarm()
            if self.use_voice:
                self.voice_manager.set_mute(True)
            return {}
            
        # 取消静音
        def on_unmute(cmd, result, extra):
            if self.use_voice:
                self.voice_manager.set_mute(False)
            return {}
            
        # 注册回调
        self.voice_manager.on_command(VoiceCommand.QUERY_STATUS, on_query_status)
        self.voice_manager.on_command(VoiceCommand.QUERY_FATIGUE, on_query_status)
        self.voice_manager.on_command(VoiceCommand.START_MONITORING, on_start)
        self.voice_manager.on_command(VoiceCommand.STOP_MONITORING, on_stop)
        self.voice_manager.on_command(VoiceCommand.MUTE, on_mute)
        self.voice_manager.on_command(VoiceCommand.UNMUTE, on_unmute)
        
        # 开始语音监听
        self.voice_manager.start_listening()
        
    def _on_threshold_change(self, new_thresholds, base_thresholds):
        """
        阈值变化回调
        """
        with self._lock:
            self.status.current_thresholds = {
                'eye_ar_threshold': new_thresholds.eye_ar_threshold,
                'perclos_threshold': new_thresholds.perclos_threshold,
                'yawn_threshold': new_thresholds.yawn_threshold,
                'risk_multiplier': new_thresholds.risk_multiplier
            }
            self.status.risk_multiplier = new_thresholds.risk_multiplier
            
    def _on_risk_change(self, environment, risk_level):
        """
        风险变化回调
        """
        with self._lock:
            self.status.road_condition = environment.road_condition.value
            self.status.weather_condition = environment.weather_condition.value
            self.status.risk_level = risk_level['index']
            
    def start(self):
        """
        开始监测
        """
        print(f"\n正在打开视频源: {self.video_source}")
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print(f"错误: 无法打开视频源 {self.video_source}")
            return False
            
        # 设置分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        
        print("视频源已打开")
        print("\n操作说明:")
        print("  - 按 'q' 键退出")
        print("  - 按 'r' 键重置状态")
        print("  - 按 'v' 键切换语音监听")
        print("  - 按 '1' 模拟干燥路面")
        print("  - 按 '2' 模拟湿滑路面")
        print("  - 按 '3' 模拟结冰路面")
        print("  - 按 '4' 模拟冻雨路面")
        print("\n开始实时监测...\n")
        
        self._start_time = time.time()
        
        try:
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                
                if not ret:
                    print("无法读取视频帧")
                    break
                    
                # 处理帧
                processed_frame = self._process_frame(frame)
                
                # 显示
                cv2.imshow('增强版驾驶员疲劳监测系统', processed_frame)
                
                # 键盘处理
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n正在退出...")
                    break
                elif key == ord('r'):
                    self._reset()
                    print("状态已重置")
                elif key == ord('v'):
                    if self.use_voice:
                        if self.voice_manager._is_listening:
                            self.voice_manager.stop_listening()
                            print("语音监听已停止")
                        else:
                            self.voice_manager.start_listening()
                            print("语音监听已启动")
                elif key == ord('1'):
                    self._simulate_road_condition(RoadCondition.DRY)
                elif key == ord('2'):
                    self._simulate_road_condition(RoadCondition.WET)
                elif key == ord('3'):
                    self._simulate_road_condition(RoadCondition.ICE)
                elif key == ord('4'):
                    self._simulate_road_condition(RoadCondition.FROZEN_RAIN)
                    
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            self._cleanup()
            
        return True
        
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        处理单帧
        
        参数:
            frame: 输入帧
            
        返回:
            处理后的帧
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 更新帧计数
        self._frame_count += 1
        self.status.frame_count = self._frame_count
        
        # 计算FPS
        if self._frame_count % 30 == 0:
            elapsed = time.time() - self._start_time
            self.status.fps = self._frame_count / elapsed
            
        # ========== 1. 基础人脸检测 ==========
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detector.detect(rgb_frame)
        
        if not results.multi_face_landmarks:
            # 未检测到人脸
            display_frame = self._draw_no_face_warning(display_frame)
            self.status.face_detected = False
            return display_frame
            
        self.status.face_detected = True
        
        # 获取主要人脸
        face_landmarks = results.multi_face_landmarks[0]
        face_box = self.face_detector.get_face_box(face_landmarks, w, h)
        
        # ========== 2. 眼部检测 ==========
        left_eye_pts = self.eye_tracker.get_eye_landmarks(face_landmarks, 'left')
        right_eye_pts = self.eye_tracker.get_eye_landmarks(face_landmarks, 'right')
        
        ear_left = self.eye_tracker.calculate_ear(left_eye_pts)
        ear_right = self.eye_tracker.calculate_ear(right_eye_pts)
        ear_avg = (ear_left + ear_right) / 2
        
        self.status.eye_ar_left = ear_left
        self.status.eye_ar_right = ear_right
        
        # 更新眼动跟踪器
        is_eye_closed = self.eye_tracker.update(ear_avg)
        
        # PERCLOS
        perclos = self.eye_tracker.get_perclos()
        self.status.perclos = perclos
        
        # ========== 3. 墨镜穿透检测（新功能）==========
        if self.use_sunglass_detection:
            # 提取眼部ROI
            left_eye_roi = self._extract_eye_roi(frame, left_eye_pts, w, h)
            right_eye_roi = self._extract_eye_roi(frame, right_eye_pts, w, h)
            
            # 灰度图（用于光流）
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 处理左眼
            if left_eye_roi is not None:
                sunglass_result = self.sunglass_detector.process(
                    left_eye_roi,
                    full_frame_gray=gray if self._prev_gray is not None else None
                )
                
                self.status.sunglass_status = sunglass_result['sunglass_status'].value
                self.status.eye_status = sunglass_result['eye_status'].value
                self.status.eye_openness = sunglass_result['eye_openness']
                self.status.sunglass_confidence = sunglass_result['confidence']
                
            self._prev_gray = gray.copy()
            
        # ========== 4. 哈欠检测 ==========
        mouth_pts = self.yawn_detector.get_mouth_landmarks(face_landmarks)
        mouth_ratio = self.yawn_detector.calculate_mouth_ratio(mouth_pts)
        self.status.is_yawning = self.yawn_detector.update(mouth_ratio)
        
        # ========== 5. 头部姿态 ==========
        head_pose = self.head_pose_estimator.estimate_pose(face_landmarks, w, h)
        self.status.head_pitch = head_pose['pitch']
        self.status.head_yaw = head_pose['yaw']
        
        # ========== 6. 呼吸监测（新功能）==========
        if self.use_respiration:
            resp_result = self.respiration_monitor.process_frame(frame, face_box)
            
            self.status.respiratory_rate = resp_result['respiratory_rate']
            self.status.respiratory_status = resp_result['respiratory_status'].value
            self.status.is_inhaling = resp_result['is_inhaling']
            self.status.is_exhaling = resp_result['is_exhaling']
            self.status.respiration_alarm = resp_result['alarm_level']
            
        # ========== 7. 个性化疲劳检测（新功能）==========
        if self.use_personalization:
            # 获取自适应阈值
            personalized_thresholds = self.personalized_detector.get_personalized_thresholds()
            self.status.personalized_thresholds = personalized_thresholds
            
            # 结合风险自适应的阈值
            final_ear_threshold = personalized_thresholds.get('eye_closed_threshold', 0.25)
            if self.use_risk_adaptation and self.status.current_thresholds:
                # 风险自适应调整
                final_ear_threshold *= self.status.risk_multiplier
                
            # 检测疲劳
            fatigue_level, fatigue_conf, fatigue_reason = self.personalized_detector.process_frame(
                eye_ar=ear_avg,
                perclos=perclos,
                is_yawning=self.status.is_yawning,
                head_pitch=self.status.head_pitch,
                head_yaw=self.status.head_yaw,
                respiration_rate=self.status.respiratory_rate
            )
            
            self.status.fatigue_level = fatigue_level
            self.status.fatigue_confidence = fatigue_conf
            self.status.fatigue_reason = fatigue_reason
            
            # 获取适应状态
            adaptation_status = self.personalized_detector.get_adaptation_status()
            self.status.adaptation_score = adaptation_status['adaptation_score']
            self.status.behavior_type = adaptation_status['behavior_type']
        else:
            # 传统方法
            fatigue_level = self._calculate_fatigue_traditional(
                is_eye_closed, perclos,
                self.status.is_yawning,
                head_pose['pitch'], head_pose['yaw']
            )
            self.status.fatigue_level = fatigue_level
            self.status.fatigue_confidence = 0.5
            self.status.fatigue_reason = "传统检测"
            
        # ========== 8. 报警 ==========
        # 结合风险等级
        alarm_level = self.status.fatigue_level
        if self.use_risk_adaptation:
            # 高风险环境下升级报警
            if self.status.risk_level >= 2 and alarm_level >= 1:
                alarm_level = min(3, alarm_level + 1)
                
        # 呼吸报警
        if self.status.respiration_alarm > alarm_level:
            alarm_level = self.status.respiration_alarm
            
        _, _ = self.alarm_system.update_alarm_level(alarm_level)
        
        # ========== 9. 可视化 ==========
        # 基础绘制
        display_frame = self._draw_basic_info(
            display_frame,
            face_landmarks,
            left_eye_pts, right_eye_pts,
            mouth_pts,
            ear_left, ear_right, perclos,
            mouth_ratio,
            head_pose
        )
        
        # 风险自适应可视化
        if self.use_risk_adaptation:
            display_frame = self.risk_visualizer.draw_on_frame(display_frame)
            
        # 墨镜检测可视化
        if self.use_sunglass_detection:
            display_frame = self.sunglass_visualizer.draw_status(
                display_frame,
                {
                    'sunglass_status': SunglassStatus(self.status.sunglass_status),
                    'eye_status': EyeStatus(self.status.eye_status),
                    'eye_openness': self.status.eye_openness,
                    'confidence': self.status.sunglass_confidence,
                    'method_used': 'combined'
                },
                position=(10, 250)
            )
            
        # 呼吸监测可视化
        if self.use_respiration:
            display_frame = self.respiration_visualizer.draw_on_frame(
                display_frame,
                {
                    'respiratory_rate': self.status.respiratory_rate,
                    'respiratory_status': RespiratoryStatus(self.status.respiratory_status),
                    'is_inhaling': self.status.is_inhaling,
                    'is_exhaling': self.status.is_exhaling,
                    'confidence': 0.8,
                    'signal_quality': 0.7,
                    'alarm_level': self.status.respiration_alarm,
                    'avg_rate_1min': self.status.respiratory_rate
                },
                position=(10, 350)
            )
            
        # 个性化模型状态
        if self.use_personalization:
            display_frame = self._draw_personalization_status(display_frame)
            
        # 疲劳状态
        display_frame = self._draw_fatigue_status(display_frame)
        
        # FPS
        cv2.putText(display_frame, f"FPS: {self.status.fps:.1f}",
                   (w - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                   
        return display_frame
        
    def _extract_eye_roi(self,
                          frame: np.ndarray,
                          eye_points,
                          w: int,
                          h: int) -> Optional[np.ndarray]:
        """
        提取眼部ROI
        """
        if not eye_points:
            return None
            
        # 转换为像素坐标
        pts = np.array([[int(p.x * w), int(p.y * h)] for p in eye_points])
        
        # 获取边界框
        x, y, pw, ph = cv2.boundingRect(pts)
        
        # 扩展边界框
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        pw = min(frame.shape[1] - x, pw + 2 * margin)
        ph = min(frame.shape[0] - y, ph + 2 * margin)
        
        if pw <= 0 or ph <= 0:
            return None
            
        return frame[y:y+ph, x:x+pw].copy()
        
    def _calculate_fatigue_traditional(self,
                                        is_eye_closed: bool,
                                        perclos: float,
                                        is_yawning: bool,
                                        head_pitch: float,
                                        head_yaw: float) -> int:
        """
        传统方法计算疲劳等级
        """
        score = 0
        
        # 闭眼
        if is_eye_closed:
            score += 1
            
        # PERCLOS
        perclos_threshold = Config.PERCLOS_THRESHOLD
        if perclos > perclos_threshold:
            score += 1
        if perclos > perclos_threshold * 1.5:
            score += 1
            
        # 哈欠
        if is_yawning:
            score += 1
            
        # 头部姿态（低头）
        if head_pitch > 15:
            score += 1
        if head_pitch > 25:
            score += 1
            
        # 转换为等级
        if score >= 5:
            return 3
        elif score >= 3:
            return 2
        elif score >= 1:
            return 1
        else:
            return 0
            
    def _simulate_road_condition(self, condition: RoadCondition):
        """
        模拟路面状况（用于测试）
        """
        if self.use_risk_adaptation:
            self.risk_manager.override_environment(road_condition=condition)
            print(f"模拟路面状况: {condition.value}")
            
    def _draw_basic_info(self,
                          frame: np.ndarray,
                          face_landmarks,
                          left_eye_pts,
                          right_eye_pts,
                          mouth_pts,
                          ear_left: float,
                          ear_right: float,
                          perclos: float,
                          mouth_ratio: float,
                          head_pose: Dict) -> np.ndarray:
        """
        绘制基础信息
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 绘制人脸关键点
        # 简化版本
        y_pos = 60
        line_height = 20
        
        # EAR
        cv2.putText(display_frame, f"EAR L: {ear_left:.3f}  R: {ear_right:.3f}",
                   (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y_pos += line_height
        
        # PERCLOS
        perclos_color = (0, 0, 255) if perclos > Config.PERCLOS_THRESHOLD else (0, 255, 0)
        cv2.putText(display_frame, f"PERCLOS: {perclos:.1%}",
                   (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, perclos_color, 1)
        y_pos += line_height
        
        # 嘴巴
        cv2.putText(display_frame, f"Mouth: {mouth_ratio:.3f}",
                   (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y_pos += line_height
        
        # 头部姿态
        cv2.putText(display_frame,
                   f"Head: Pitch={head_pose['pitch']:.1f}° Yaw={head_pose['yaw']:.1f}°",
                   (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                   
        return display_frame
        
    def _draw_fatigue_status(self, frame: np.ndarray) -> np.ndarray:
        """
        绘制疲劳状态
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 疲劳等级标签
        level_labels = ['Normal', 'Low', 'Medium', 'High']
        level_colors = [
            (0, 255, 0),
            (0, 255, 255),
            (0, 165, 255),
            (0, 0, 255)
        ]
        
        level = self.status.fatigue_level
        color = level_colors[level]
        label = level_labels[level]
        
        # 状态指示器
        indicator_size = 50
        indicator_x = w - indicator_size - 20
        indicator_y = h - indicator_size - 20
        
        cv2.rectangle(display_frame,
                     (indicator_x, indicator_y),
                     (indicator_x + indicator_size, indicator_y + indicator_size),
                     color, -1)
        cv2.rectangle(display_frame,
                     (indicator_x, indicator_y),
                     (indicator_x + indicator_size, indicator_y + indicator_size),
                     (255, 255, 255), 2)
                     
        # 状态文字
        cv2.putText(display_frame, f"Fatigue: {label}",
                   (10, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                   
        if self.status.fatigue_reason:
            cv2.putText(display_frame, f"Reason: {self.status.fatigue_reason}",
                       (10, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                       
        return display_frame
        
    def _draw_personalization_status(self, frame: np.ndarray) -> np.ndarray:
        """
        绘制个性化状态
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 在右上角显示
        x = w - 180
        y = 70
        
        cv2.putText(display_frame, f"【个性化模型】",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        y += 20
        
        # 驾驶员ID
        cv2.putText(display_frame, f"驾驶员: {self.status.driver_id}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y += 15
        
        # 适应度评分
        score = self.status.adaptation_score
        score_color = (0, 255, 0) if score > 0.5 else (0, 255, 255) if score > 0.2 else (128, 128, 128)
        
        cv2.putText(display_frame, f"适应度: {score:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, score_color, 1)
        y += 15
        
        # 行为类型
        cv2.putText(display_frame, f"驾驶风格: {self.status.behavior_type}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                   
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
        
        cv2.putText(display_frame, "No Face Detected!",
                   (w // 4, h // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                   
        return display_frame
        
    def _reset(self):
        """
        重置状态
        """
        self.eye_tracker = EyeTracker(
            ear_threshold=Config.EYE_AR_THRESHOLD,
            consecutive_frames=Config.EYE_AR_CONSEC_FRAMES
        )
        self.yawn_detector = YawnDetector(
            yawn_threshold=Config.YAWN_THRESHOLD,
            consecutive_frames=Config.YAWN_CONSEC_FRAMES
        )
        self.alarm_system.stop_alarm()
        
        if self.use_sunglass_detection:
            self.sunglass_detector.reset()
            self._prev_gray = None
            
        if self.use_respiration:
            self.respiration_monitor.respiration_detector.reset()
            
        self._frame_count = 0
        self._start_time = time.time()
        
    def _cleanup(self):
        """
        清理资源
        """
        if self.cap:
            self.cap.release()
            
        if self.use_risk_adaptation:
            self.risk_manager.stop()
            
        if self.use_voice:
            self.voice_manager.stop_listening()
            
        if self.use_personalization:
            self.personalized_detector.save()
            
        self.alarm_system.stop_alarm()
        cv2.destroyAllWindows()
        
        print("\n系统已关闭")


def main():
    """
    主函数
    """
    banner = """
╔══════════════════════════════════════════════════════════════╗
║         增强版驾驶员疲劳监测系统                               ║
║    Enhanced Driver Fatigue Monitoring System                  ║
╠══════════════════════════════════════════════════════════════╣
║  新增功能:                                                     ║
║  ✓ 冻雨/冰雪路面驾驶风险自适应（长春冬季特供）                ║
║  ✓ 光流辅助的墨镜穿透检测（应对强光与墨镜）                  ║
║  ✓ 基于呼吸频率的生命体征监测（座舱健康安全）                ║
║  ✓ 方言/本地化语音交互指令（东北话模式）                     ║
║  ✓ 基于驾驶风格的个性化疲劳模型（自适应学习）                ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)
    
    # 创建监测系统
    monitor = EnhancedFatigueMonitor(
        video_source=0,
        driver_id="default_driver",
        use_voice=True,
        use_risk_adaptation=True,
        use_sunglass_detection=True,
        use_respiration=True,
        use_personalization=True,
        city="长春"
    )
    
    # 启动
    monitor.start()


if __name__ == "__main__":
    main()
