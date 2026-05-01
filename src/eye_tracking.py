import cv2
import numpy as np
from typing import List, Tuple, Optional
from collections import deque


class EyeTracker:
    def __init__(self, 
                 ear_threshold: float = 0.25,
                 ear_consec_frames: int = 48,
                 perclos_window_size: int = 300):
        """
        初始化眼睛跟踪器
        
        参数:
            ear_threshold: 眼睛纵横比阈值
            ear_consec_frames: 连续闭眼帧数阈值
            perclos_window_size: PERCLOS计算窗口大小（帧数）
        """
        self.ear_threshold = ear_threshold
        self.ear_consec_frames = ear_consec_frames
        self.perclos_window_size = perclos_window_size
        
        # 状态跟踪
        self.eye_closed_frames = 0
        self.is_eye_closed = False
        
        # PERCLOS计算
        self.eye_status_history = deque(maxlen=perclos_window_size)
        
        # 左眼关键点索引 (MediaPipe Face Mesh)
        self.LEFT_EYE_TOP = 159
        self.LEFT_EYE_BOTTOM = 145
        self.LEFT_EYE_LEFT = 33
        self.LEFT_EYE_RIGHT = 133
        
        # 右眼关键点索引
        self.RIGHT_EYE_TOP = 386
        self.RIGHT_EYE_BOTTOM = 374
        self.RIGHT_EYE_LEFT = 362
        self.RIGHT_EYE_RIGHT = 263
        
    def calculate_ear(self, 
                      landmarks: List[Tuple[float, float, float]], 
                      eye: str) -> float:
        """
        计算眼睛纵横比 (Eye Aspect Ratio, EAR)
        
        参数:
            landmarks: 人脸关键点列表
            eye: 'left' 或 'right'
            
        返回:
            眼睛纵横比
        """
        if eye.lower() == 'left':
            top = landmarks[self.LEFT_EYE_TOP]
            bottom = landmarks[self.LEFT_EYE_BOTTOM]
            left = landmarks[self.LEFT_EYE_LEFT]
            right = landmarks[self.LEFT_EYE_RIGHT]
        elif eye.lower() == 'right':
            top = landmarks[self.RIGHT_EYE_TOP]
            bottom = landmarks[self.RIGHT_EYE_BOTTOM]
            left = landmarks[self.RIGHT_EYE_LEFT]
            right = landmarks[self.RIGHT_EYE_RIGHT]
        else:
            raise ValueError("eye参数必须为 'left' 或 'right'")
        
        # 计算垂直距离
        vertical_dist = self._calculate_distance(top, bottom)
        
        # 计算水平距离
        horizontal_dist = self._calculate_distance(left, right)
        
        # 计算EAR
        if horizontal_dist == 0:
            return 0.0
        
        ear = vertical_dist / horizontal_dist
        return ear
    
    def calculate_average_ear(self, 
                               landmarks: List[Tuple[float, float, float]]) -> float:
        """
        计算双眼的平均EAR
        
        参数:
            landmarks: 人脸关键点列表
            
        返回:
            平均眼睛纵横比
        """
        left_ear = self.calculate_ear(landmarks, 'left')
        right_ear = self.calculate_ear(landmarks, 'right')
        
        average_ear = (left_ear + right_ear) / 2.0
        return average_ear
    
    def is_eye_closed_status(self, ear: float) -> bool:
        """
        根据EAR判断眼睛是否闭合
        
        参数:
            ear: 眼睛纵横比
            
        返回:
            眼睛是否闭合
        """
        return ear < self.ear_threshold
    
    def update_eye_status(self, ear: float) -> Tuple[bool, int]:
        """
        更新眼睛状态
        
        参数:
            ear: 当前帧的眼睛纵横比
            
        返回:
            (是否检测到连续闭眼, 连续闭眼帧数)
        """
        is_closed = self.is_eye_closed_status(ear)
        
        # 记录状态到历史（用于PERCLOS计算）
        self.eye_status_history.append(1 if is_closed else 0)
        
        if is_closed:
            self.eye_closed_frames += 1
            self.is_eye_closed = True
        else:
            self.is_eye_closed = False
            # 不重置计数，而是让它在非闭合时自然衰减或保持
            # 这里选择只在闭合时增加，用于统计连续闭合时间
            if self.eye_closed_frames > 0:
                self.eye_closed_frames = 0
        
        # 检查是否达到连续闭眼阈值
        is_long_closed = self.eye_closed_frames >= self.ear_consec_frames
        
        return is_long_closed, self.eye_closed_frames
    
    def get_perclos(self) -> float:
        """
        计算当前的PERCLOS值
        
        PERCLOS = 闭眼帧数 / 总帧数 * 100%
        
        返回:
            PERCLOS值 (0.0 - 100.0)
        """
        if len(self.eye_status_history) == 0:
            return 0.0
        
        closed_frames = sum(self.eye_status_history)
        total_frames = len(self.eye_status_history)
        
        perclos = (closed_frames / total_frames) * 100.0
        return perclos
    
    def reset(self):
        """
        重置眼睛跟踪器状态
        """
        self.eye_closed_frames = 0
        self.is_eye_closed = False
        self.eye_status_history.clear()
    
    def draw_eye_info(self, 
                       image: np.ndarray, 
                       ear: float, 
                       perclos: float,
                       is_closed: bool,
                       position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        在图像上绘制眼睛状态信息
        
        参数:
            image: 输入图像
            ear: 眼睛纵横比
            perclos: PERCLOS值
            is_closed: 是否连续闭眼
            position: 文本绘制位置
            
        返回:
            绘制了信息的图像
        """
        image_copy = image.copy()
        h, w, _ = image_copy.shape
        x, y = position
        
        # 绘制EAR值
        cv2.putText(image_copy, f"EAR: {ear:.2f}", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制PERCLOS值
        cv2.putText(image_copy, f"PERCLOS: {perclos:.1f}%", (x, y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制眼睛状态
        status_text = "Eye Status: OPEN"
        status_color = (0, 255, 0)
        if is_closed:
            status_text = "Eye Status: CLOSED"
            status_color = (0, 0, 255)
            
        cv2.putText(image_copy, status_text, (x, y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # 绘制EAR阈值参考线（用于调试）
        # 在右侧绘制一个可视化的EAR指示器
        indicator_x = w - 100
        indicator_y = 30
        indicator_height = 100
        indicator_width = 20
        
        # 背景
        cv2.rectangle(image_copy, (indicator_x, indicator_y), 
                     (indicator_x + indicator_width, indicator_y + indicator_height), 
                     (50, 50, 50), -1)
        
        # 阈值线
        threshold_y = int(indicator_y + indicator_height * (1 - self.ear_threshold))
        cv2.line(image_copy, (indicator_x, threshold_y), 
                (indicator_x + indicator_width, threshold_y), 
                (0, 0, 255), 2)
        
        # 当前EAR值
        ear_clamped = max(0.0, min(1.0, ear))
        current_y = int(indicator_y + indicator_height * (1 - ear_clamped))
        cv2.rectangle(image_copy, (indicator_x, current_y), 
                     (indicator_x + indicator_width, indicator_y + indicator_height), 
                     (0, 255, 0) if ear_clamped >= self.ear_threshold else (0, 0, 255), 
                     -1)
        
        return image_copy
    
    def _calculate_distance(self, 
                           point1: Tuple[float, float, float], 
                           point2: Tuple[float, float, float]) -> float:
        """
        计算两个关键点之间的欧氏距离（忽略z轴）
        
        参数:
            point1: 第一个点 (x, y, z)
            point2: 第二个点 (x, y, z)
            
        返回:
            两点之间的距离
        """
        x1, y1, _ = point1
        x2, y2, _ = point2
        
        distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        return distance


def calculate_perclos(eye_status_history: List[int]) -> float:
    """
    独立函数：根据眼睛状态历史计算PERCLOS
    
    参数:
        eye_status_history: 眼睛状态历史列表，1表示闭眼，0表示睁眼
        
    返回:
        PERCLOS值 (0.0 - 100.0)
    """
    if not eye_status_history:
        return 0.0
    
    closed_frames = sum(eye_status_history)
    total_frames = len(eye_status_history)
    
    perclos = (closed_frames / total_frames) * 100.0
    return perclos
