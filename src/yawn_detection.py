import cv2
import numpy as np
from typing import List, Tuple, Optional
from collections import deque
import time


class YawnDetector:
    def __init__(self,
                 mouth_threshold: float = 0.6,
                 yawn_consec_frames: int = 20,
                 frequency_window: int = 60,
                 frequency_threshold: float = 3.0):
        """
        初始化哈欠检测器
        
        参数:
            mouth_threshold: 嘴巴张开阈值（相对于面部高度的比例）
            yawn_consec_frames: 连续张嘴帧数阈值
            frequency_window: 哈欠频率计算窗口（秒）
            frequency_threshold: 哈欠频率阈值（次/分钟）
        """
        self.mouth_threshold = mouth_threshold
        self.yawn_consec_frames = yawn_consec_frames
        self.frequency_window = frequency_window
        self.frequency_threshold = frequency_threshold
        
        # 状态跟踪
        self.mouth_open_frames = 0
        self.is_yawning = False
        self.yawn_count = 0
        
        # 哈欠历史（记录哈欠发生的时间戳）
        self.yawn_history = deque()
        
        # 嘴巴关键点索引 (MediaPipe Face Mesh)
        # 嘴唇上下关键点
        self.MOUTH_TOP = 13  # 上唇中心
        self.MOUTH_BOTTOM = 14  # 下唇中心
        # 嘴角关键点
        self.MOUTH_LEFT = 78  # 左嘴角
        self.MOUTH_RIGHT = 308  # 右嘴角
        # 面部高度参考点
        self.FACE_TOP = 10  # 额头顶部
        self.FACE_BOTTOM = 152  # 下巴底部
        
    def calculate_mouth_ratio(self, 
                               landmarks: List[Tuple[float, float, float]]) -> float:
        """
        计算嘴巴张开比例
        
        计算方法：
        1. 计算嘴唇垂直距离
        2. 计算面部高度（从额头到下巴）
        3. 嘴巴比例 = 嘴唇垂直距离 / 面部高度
        
        参数:
            landmarks: 人脸关键点列表
            
        返回:
            嘴巴张开比例
        """
        # 获取嘴唇关键点
        mouth_top = landmarks[self.MOUTH_TOP]
        mouth_bottom = landmarks[self.MOUTH_BOTTOM]
        
        # 获取面部参考点
        face_top = landmarks[self.FACE_TOP]
        face_bottom = landmarks[self.FACE_BOTTOM]
        
        # 计算嘴唇垂直距离
        mouth_vertical_dist = self._calculate_distance(mouth_top, mouth_bottom)
        
        # 计算面部高度
        face_height = self._calculate_distance(face_top, face_bottom)
        
        # 计算嘴巴比例
        if face_height == 0:
            return 0.0
        
        mouth_ratio = mouth_vertical_dist / face_height
        return mouth_ratio
    
    def calculate_mouth_aspect_ratio(self, 
                                      landmarks: List[Tuple[float, float, float]]) -> float:
        """
        计算嘴巴纵横比 (Mouth Aspect Ratio, MAR)
        
        类似于眼睛的EAR，计算嘴巴的纵横比
        MAR = (上唇-下唇距离) / (左嘴角-右嘴角距离)
        
        参数:
            landmarks: 人脸关键点列表
            
        返回:
            嘴巴纵横比
        """
        # 获取关键点
        mouth_top = landmarks[self.MOUTH_TOP]
        mouth_bottom = landmarks[self.MOUTH_BOTTOM]
        mouth_left = landmarks[self.MOUTH_LEFT]
        mouth_right = landmarks[self.MOUTH_RIGHT]
        
        # 计算垂直距离
        vertical_dist = self._calculate_distance(mouth_top, mouth_bottom)
        
        # 计算水平距离
        horizontal_dist = self._calculate_distance(mouth_left, mouth_right)
        
        # 计算MAR
        if horizontal_dist == 0:
            return 0.0
        
        mar = vertical_dist / horizontal_dist
        return mar
    
    def is_mouth_open(self, mouth_ratio: float) -> bool:
        """
        根据嘴巴比例判断是否张嘴
        
        参数:
            mouth_ratio: 嘴巴张开比例
            
        返回:
            是否张嘴
        """
        return mouth_ratio > self.mouth_threshold
    
    def update_yawn_status(self, mouth_ratio: float) -> Tuple[bool, int]:
        """
        更新哈欠状态
        
        参数:
            mouth_ratio: 当前帧的嘴巴张开比例
            
        返回:
            (是否检测到新的哈欠, 连续张嘴帧数)
        """
        is_open = self.is_mouth_open(mouth_ratio)
        new_yawn_detected = False
        
        if is_open:
            self.mouth_open_frames += 1
            
            # 检查是否达到哈欠持续时间阈值
            if self.mouth_open_frames >= self.yawn_consec_frames and not self.is_yawning:
                # 检测到新的哈欠
                self.is_yawning = True
                self.yawn_count += 1
                self.yawn_history.append(time.time())
                new_yawn_detected = True
        else:
            # 嘴巴闭合，重置状态
            if self.is_yawning:
                self.is_yawning = False
            self.mouth_open_frames = 0
        
        # 清理过期的哈欠历史
        self._cleanup_old_yawns()
        
        return new_yawn_detected, self.mouth_open_frames
    
    def get_yawn_frequency(self) -> float:
        """
        计算当前的哈欠频率（次/分钟）
        
        返回:
            哈欠频率
        """
        if len(self.yawn_history) == 0:
            return 0.0
        
        # 计算当前时间窗口内的哈欠数量
        current_time = time.time()
        start_time = current_time - self.frequency_window
        
        recent_yawns = [t for t in self.yawn_history if t >= start_time]
        yawn_count = len(recent_yawns)
        
        # 转换为每分钟的频率
        if self.frequency_window > 0:
            frequency = (yawn_count / self.frequency_window) * 60.0
        else:
            frequency = 0.0
        
        return frequency
    
    def is_high_yawn_frequency(self) -> bool:
        """
        判断是否为高哈欠频率
        
        返回:
            是否超过频率阈值
        """
        frequency = self.get_yawn_frequency()
        return frequency >= self.frequency_threshold
    
    def get_total_yawn_count(self) -> int:
        """
        获取总哈欠次数
        
        返回:
            总哈欠次数
        """
        return self.yawn_count
    
    def reset(self):
        """
        重置哈欠检测器状态
        """
        self.mouth_open_frames = 0
        self.is_yawning = False
        self.yawn_count = 0
        self.yawn_history.clear()
    
    def draw_yawn_info(self,
                        image: np.ndarray,
                        mouth_ratio: float,
                        yawn_frequency: float,
                        total_yawns: int,
                        is_yawning: bool,
                        position: Tuple[int, int] = (10, 120)) -> np.ndarray:
        """
        在图像上绘制哈欠信息
        
        参数:
            image: 输入图像
            mouth_ratio: 嘴巴张开比例
            yawn_frequency: 哈欠频率
            total_yawns: 总哈欠次数
            is_yawning: 是否正在打哈欠
            position: 文本绘制位置
            
        返回:
            绘制了信息的图像
        """
        image_copy = image.copy()
        x, y = position
        
        # 绘制嘴巴比例
        cv2.putText(image_copy, f"Mouth Ratio: {mouth_ratio:.2f}", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制哈欠频率
        cv2.putText(image_copy, f"Yawn Frequency: {yawn_frequency:.1f}/min", (x, y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制总哈欠次数
        cv2.putText(image_copy, f"Total Yawns: {total_yawns}", (x, y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制哈欠状态
        status_text = "Mouth: CLOSED"
        status_color = (0, 255, 0)
        if is_yawning:
            status_text = "Status: YAWNING!"
            status_color = (0, 0, 255)
        elif self.is_mouth_open(mouth_ratio):
            status_text = "Mouth: OPEN"
            status_color = (0, 255, 255)
            
        cv2.putText(image_copy, status_text, (x, y + 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # 绘制高频率警告
        if self.is_high_yawn_frequency():
            cv2.putText(image_copy, "WARNING: High Yawn Frequency!", (x, y + 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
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
    
    def _cleanup_old_yawns(self):
        """
        清理超过时间窗口的哈欠记录
        """
        current_time = time.time()
        cutoff_time = current_time - self.frequency_window
        
        # 移除超过时间窗口的记录
        while self.yawn_history and self.yawn_history[0] < cutoff_time:
            self.yawn_history.popleft()
