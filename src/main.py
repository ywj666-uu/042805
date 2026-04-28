import cv2
import numpy as np
import time
import sys
import os
from typing import Optional, Dict, Tuple

# 添加src目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from src.face_detection import FaceDetector
from src.eye_tracking import EyeTracker
from src.yawn_detection import YawnDetector
from src.head_pose import HeadPoseEstimator
from src.feature_extraction import FeatureExtractor
from src.fatigue_classifier import RuleBasedFatigueClassifier, FatigueScoreCalculator
from src.alarm_system import AlarmSystem, VisualAlarmIndicator


class FatigueMonitor:
    def __init__(self, config: Config = None):
        """
        初始化疲劳监测系统
        
        参数:
            config: 配置对象
        """
        self.config = config if config else Config()
        
        # 初始化各个模块
        self.face_detector = FaceDetector(
            min_detection_confidence=self.config.FACE_DETECTION_CONFIDENCE,
            min_tracking_confidence=self.config.FACE_LANDMARKS_CONFIDENCE
        )
        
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
        
        self.feature_extractor = FeatureExtractor(
            feature_dimension=self.config.FEATURE_DIMENSION
        )
        
        self.fatigue_classifier = RuleBasedFatigueClassifier(
            perclos_threshold=self.config.PERCLOS_THRESHOLD * 100,
            yawn_frequency_threshold=self.config.YAWN_FREQUENCY_THRESHOLD,
            head_pose_threshold=self.config.HEAD_POSE_THRESHOLD_YAW
        )
        
        self.fatigue_calculator = FatigueScoreCalculator()
        
        self.alarm_system = AlarmSystem(
            level1_duration=self.config.ALARM_LEVEL1_DURATION,
            level2_duration=self.config.ALARM_LEVEL2_DURATION,
            level3_duration=self.config.ALARM_LEVEL3_DURATION,
            level1_freq=self.config.ALARM_FREQUENCY_LEVEL1,
            level2_freq=self.config.ALARM_FREQUENCY_LEVEL2,
            level3_freq=self.config.ALARM_FREQUENCY_LEVEL3,
            enable_sound=True
        )
        
        self.visual_indicator = VisualAlarmIndicator()
        
        # 视频捕获对象
        self.video_capture = None
        self.is_running = False
        
        # 性能统计
        self.frame_count = 0
        self.start_time = None
        self.fps = 0.0
        
        # 状态存储
        self.last_state = {
            'fatigue_class': 0,
            'fatigue_score': 0.0,
            'alarm_level': 0
        }
        
    def start_video_capture(self, source=None):
        """
        启动视频捕获
        
        参数:
            source: 视频源（0表示摄像头，或视频文件路径）
        """
        if source is None:
            source = self.config.VIDEO_SOURCE
            
        self.video_capture = cv2.VideoCapture(source)
        
        # 设置视频参数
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
        # 复制帧用于显示
        display_frame = frame.copy()
        
        # 1. 人脸检测和关键点定位
        landmarks = self.face_detector.detect(frame)
        
        if landmarks is None:
            # 未检测到人脸
            display_frame = self._draw_no_face_warning(display_frame)
            return display_frame, {'face_detected': False}
            
        # 2. 眼睛跟踪和PERCLOS计算
        ear = self.eye_tracker.calculate_average_ear(landmarks)
        is_long_closed, closed_frames = self.eye_tracker.update_eye_status(ear)
        perclos = self.eye_tracker.get_perclos()
        
        # 3. 哈欠检测
        mouth_ratio = self.yawn_detector.calculate_mouth_ratio(landmarks)
        is_new_yawn, open_frames = self.yawn_detector.update_yawn_status(mouth_ratio)
        yawn_frequency = self.yawn_detector.get_yawn_frequency()
        total_yawns = self.yawn_detector.get_total_yawn_count()
        is_currently_yawning = self.yawn_detector.is_yawning
        
        # 4. 头部姿态估计
        head_pose = self.head_pose_estimator.estimate_pose(landmarks)
        is_abnormal_pose, abnormal_frames = self.head_pose_estimator.update_pose_status(head_pose)
        
        # 5. 特征提取
        features = self.feature_extractor.extract_features(
            ear=ear,
            perclos=perclos,
            mouth_ratio=mouth_ratio,
            yawn_frequency=yawn_frequency,
            head_pose=head_pose,
            is_eye_closed=is_long_closed,
            is_yawning=is_currently_yawning,
            is_abnormal_pose=is_abnormal_pose
        )
        
        # 6. 疲劳分类
        fatigue_class, raw_score, factor_scores = self.fatigue_classifier.classify(
            perclos=perclos,
            yawn_frequency=yawn_frequency,
            head_pose=head_pose,
            is_eye_closed=is_long_closed,
            is_yawning=is_currently_yawning,
            is_abnormal_pose=is_abnormal_pose
        )
        
        # 平滑疲劳评分
        smoothed_class, smoothed_score = self.fatigue_calculator.update_score(
            fatigue_class, raw_score
        )
        
        # 7. 报警系统
        alarm_level = self.fatigue_classifier.get_alarm_level(smoothed_class)
        alarm_triggered, alarm_description = self.alarm_system.update_alarm_level(alarm_level)
        
        # 8. 绘制可视化结果
        display_frame = self._draw_results(
            display_frame,
            landmarks=landmarks,
            ear=ear,
            perclos=perclos,
            is_long_closed=is_long_closed,
            mouth_ratio=mouth_ratio,
            yawn_frequency=yawn_frequency,
            total_yawns=total_yawns,
            is_currently_yawning=is_currently_yawning,
            head_pose=head_pose,
            is_abnormal_pose=is_abnormal_pose,
            fatigue_class=smoothed_class,
            fatigue_score=smoothed_score,
            alarm_level=alarm_level
        )
        
        # 9. 计算FPS
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0:
            self.fps = self.frame_count / elapsed_time
            
        # 绘制FPS
        cv2.putText(display_frame, f"FPS: {self.fps:.1f}", 
                   (display_frame.shape[1] - 150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 收集状态信息
        state_info = {
            'face_detected': True,
            'ear': ear,
            'perclos': perclos,
            'is_eye_closed': is_long_closed,
            'mouth_ratio': mouth_ratio,
            'yawn_frequency': yawn_frequency,
            'total_yawns': total_yawns,
            'is_yawning': is_currently_yawning,
            'head_pose': head_pose,
            'is_abnormal_pose': is_abnormal_pose,
            'fatigue_class': smoothed_class,
            'fatigue_score': smoothed_score,
            'raw_score': raw_score,
            'factor_scores': factor_scores,
            'alarm_level': alarm_level,
            'alarm_triggered': alarm_triggered,
            'alarm_description': alarm_description,
            'fps': self.fps
        }
        
        # 更新最后状态
        self.last_state = state_info
        
        return display_frame, state_info
    
    def _draw_results(self,
                      frame: np.ndarray,
                      landmarks: list,
                      ear: float,
                      perclos: float,
                      is_long_closed: bool,
                      mouth_ratio: float,
                      yawn_frequency: float,
                      total_yawns: int,
                      is_currently_yawning: bool,
                      head_pose: Optional[Dict],
                      is_abnormal_pose: bool,
                      fatigue_class: int,
                      fatigue_score: float,
                      alarm_level: int) -> np.ndarray:
        """
        绘制所有检测结果
        
        参数:
            frame: 输入图像帧
            各种检测结果
            
        返回:
            绘制了结果的图像帧
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 1. 绘制人脸关键点
        if self.config.SHOW_LANDMARKS:
            display_frame = self.face_detector.draw_landmarks(display_frame, landmarks)
            
        # 2. 绘制眼睛信息
        if self.config.SHOW_EYE_AR:
            display_frame = self.eye_tracker.draw_eye_info(
                display_frame, ear, perclos, is_long_closed, (10, 30)
            )
            
        # 3. 绘制哈欠信息
        display_frame = self.yawn_detector.draw_yawn_info(
            display_frame, mouth_ratio, yawn_frequency, total_yawns, 
            is_currently_yawning, (10, 130)
        )
        
        # 4. 绘制头部姿态信息
        if self.config.SHOW_HEAD_POSE:
            display_frame = self.head_pose_estimator.draw_pose_info(
                display_frame, head_pose, is_abnormal_pose, (10, 250)
            )
            
        # 5. 绘制疲劳状态
        if self.config.SHOW_FATIGUE_STATUS:
            display_frame = self._draw_fatigue_status(
                display_frame, fatigue_class, fatigue_score, alarm_level
            )
            
        # 6. 绘制报警状态指示器
        display_frame = self._draw_alarm_indicator(display_frame, alarm_level)
        
        return display_frame
    
    def _draw_fatigue_status(self,
                             frame: np.ndarray,
                             fatigue_class: int,
                             fatigue_score: float,
                             alarm_level: int) -> np.ndarray:
        """
        绘制疲劳状态
        
        参数:
            frame: 输入图像帧
            fatigue_class: 疲劳类别
            fatigue_score: 疲劳评分
            alarm_level: 报警级别
            
        返回:
            绘制了疲劳状态的图像帧
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 获取状态信息
        state_info = self.fatigue_calculator.get_state_info(fatigue_class)
        label = state_info['label']
        color = state_info['color']
        
        # 绘制状态标签
        x, y = w - 200, h - 120
        
        # 背景矩形
        cv2.rectangle(display_frame, (x - 10, y - 30), (x + 190, y + 70),
                     (0, 0, 0), -1)
        cv2.rectangle(display_frame, (x - 10, y - 30), (x + 190, y + 70),
                     color, 2)
        
        # 状态文本
        cv2.putText(display_frame, f"Status:", (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, label, (x, y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 评分
        cv2.putText(display_frame, f"Score: {fatigue_score:.2f}", (x, y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return display_frame
    
    def _draw_alarm_indicator(self,
                              frame: np.ndarray,
                              alarm_level: int) -> np.ndarray:
        """
        绘制报警指示器
        
        参数:
            frame: 输入图像帧
            alarm_level: 报警级别
            
        返回:
            绘制了报警指示器的图像帧
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 报警指示器位置（右上角）
        indicator_size = 40
        x, y = w - indicator_size - 20, 20
        
        if alarm_level == 0:
            # 无报警 - 绿色
            color = (0, 255, 0)
            cv2.circle(display_frame, (x + indicator_size // 2, y + indicator_size // 2),
                      indicator_size // 2, color, -1)
            cv2.putText(display_frame, "OK", (x + 5, y + 28),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        else:
            # 有报警 - 使用视觉指示器的闪烁效果
            color = self.visual_indicator.get_color(alarm_level, use_flash=True)
            bg_color = self.visual_indicator.get_background_color(alarm_level)
            
            # 背景
            cv2.rectangle(display_frame, (x, y), (x + indicator_size, y + indicator_size),
                         bg_color, -1)
            # 边框
            cv2.rectangle(display_frame, (x, y), (x + indicator_size, y + indicator_size),
                         color, 3)
            
            # 报警级别文本
            alarm_text = f"!{alarm_level}"
            cv2.putText(display_frame, alarm_text, (x + 5, y + 28),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        return display_frame
    
    def _draw_no_face_warning(self, frame: np.ndarray) -> np.ndarray:
        """
        绘制未检测到人脸的警告
        
        参数:
            frame: 输入图像帧
            
        返回:
            绘制了警告的图像帧
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 半透明遮罩
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.3, display_frame, 0.7, 0, display_frame)
        
        # 警告文本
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
        
        参数:
            source: 视频源
        """
        try:
            self.start_video_capture(source)
            
            print("疲劳监测系统已启动")
            print("按 'q' 键退出")
            print("按 'r' 键重置状态")
            
            while self.is_running:
                # 读取帧
                ret, frame = self.video_capture.read()
                
                if not ret:
                    print("无法读取视频帧")
                    break
                    
                # 处理帧
                processed_frame, state_info = self.process_frame(frame)
                
                # 显示结果
                cv2.imshow('Driver Fatigue Monitor', processed_frame)
                
                # 处理键盘输入
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("正在退出...")
                    self.is_running = False
                    break
                elif key == ord('r'):
                    self.reset()
                    print("状态已重置")
                    
        except Exception as e:
            print(f"运行时错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()
            
    def reset(self):
        """
        重置所有模块状态
        """
        self.eye_tracker.reset()
        self.yawn_detector.reset()
        self.head_pose_estimator.reset()
        self.feature_extractor.reset()
        self.fatigue_calculator.reset()
        self.alarm_system.reset()
        self.visual_indicator.reset()
        
        self.frame_count = 0
        self.start_time = time.time()
        
    def stop(self):
        """
        停止监测系统
        """
        self.is_running = False
        
        if self.video_capture is not None:
            self.video_capture.release()
            
        # 停止报警
        self.alarm_system.stop_alarm()
        
        # 关闭所有窗口
        cv2.destroyAllWindows()
        
        print("疲劳监测系统已停止")
        
    def get_current_state(self) -> Dict:
        """
        获取当前状态
        
        返回:
            状态信息字典
        """
        return self.last_state
    
    def __del__(self):
        """
        析构函数
        """
        self.stop()


def main():
    """
    主函数
    """
    # 创建配置
    config = Config()
    
    # 创建监测器
    monitor = FatigueMonitor(config)
    
    # 运行
    print("=" * 50)
    print("驾驶员疲劳监测系统")
    print("Driver Fatigue Monitoring System")
    print("=" * 50)
    print()
    print("功能说明:")
    print("  - 实时检测驾驶员面部状态")
    print("  - 分析眼睛闭合度 (PERCLOS)")
    print("  - 检测哈欠频率")
    print("  - 估计头部姿态")
    print("  - 多级疲劳报警")
    print()
    print("操作说明:")
    print("  - 按 'q' 键退出程序")
    print("  - 按 'r' 键重置监测状态")
    print()
    
    # 询问是否使用测试模式
    use_test_mode = False
    test_video_path = None
    
    if config.TEST_MODE:
        test_video_path = config.TEST_VIDEO_PATH if os.path.exists(config.TEST_VIDEO_PATH) else None
        
    if test_video_path:
        print(f"测试模式: 使用视频文件 {test_video_path}")
        monitor.run(test_video_path)
    else:
        print("实时模式: 使用摄像头")
        monitor.run(0)


if __name__ == "__main__":
    main()
