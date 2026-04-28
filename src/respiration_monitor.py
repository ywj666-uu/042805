"""
基于呼吸频率的生命体征监测模块
利用摄像头捕捉驾驶员胸腹部的微小起伏，实现非接触式呼吸监测
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum
from collections import deque
import time
import threading


class RespiratoryStatus(Enum):
    """
    呼吸状态枚举
    """
    UNKNOWN = 'unknown'
    NORMAL = 'normal'               # 正常呼吸
    SLOW = 'slow'                   # 呼吸过缓
    FAST = 'fast'                   # 呼吸急促
    IRREGULAR = 'irregular'         # 呼吸不规则
    APNEA = 'apnea'                  # 呼吸暂停（危险）
    HYPOPNEA = 'hypopnea'            # 呼吸浅慢


@dataclass
class RespiratoryMetrics:
    """
    呼吸测量指标
    """
    respiratory_rate: float = 0.0      # 呼吸频率（次/分钟）
    respiratory_status: RespiratoryStatus = RespiratoryStatus.UNKNOWN
    
    amplitude: float = 0.0              # 呼吸幅度
    regularity: float = 0.0             # 呼吸规律性（0.0-1.0）
    
    # 瞬时状态
    is_inhaling: bool = False            # 是否吸气
    is_exhaling: bool = False            # 是否呼气
    phase_progress: float = 0.0          # 相位进度（0.0-1.0）
    
    # 历史统计
    avg_rate_1min: float = 0.0           # 1分钟平均
    avg_rate_5min: float = 0.0           # 5分钟平均
    
    # 质量评分
    confidence: float = 0.0               # 检测置信度
    signal_quality: float = 0.0           # 信号质量


class ChestROITracker:
    """
    胸部ROI跟踪器
    自动检测并跟踪驾驶员胸腹部区域
    """
    
    def __init__(self,
                 roi_size_ratio: float = 0.4,
                 tracking_update_interval: int = 5):
        """
        初始化胸部ROI跟踪器
        
        参数:
            roi_size_ratio: ROI大小相对于面部的比例
            tracking_update_interval: 跟踪更新间隔（帧）
        """
        self.roi_size_ratio = roi_size_ratio
        self.tracking_update_interval = tracking_update_interval
        
        # 当前ROI
        self._current_roi: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
        self._frame_count = 0
        
        # 跟踪器（可选，使用简单的光流或KCF）
        self._tracker = None
        self._use_tracker = False
        
    def detect_chest_roi(self,
                          frame: np.ndarray,
                          face_box: Optional[Tuple[int, int, int, int]] = None) -> Optional[Tuple[int, int, int, int]]:
        """
        检测胸部ROI
        
        参数:
            frame: 输入帧
            face_box: 面部边界框 (x, y, w, h)
            
        返回:
            胸部ROI (x, y, w, h)
        """
        h_frame, w_frame = frame.shape[:2]
        
        if face_box is not None:
            # 有面部信息，根据面部位置估计胸部位置
            fx, fy, fw, fh = face_box
            
            # 胸部通常在面部下方
            # 估计胸部ROI：面部正下方，宽度约为面部宽度的1.2倍
            chest_x = max(0, int(fx - fw * 0.1))
            chest_y = min(h_frame - 1, int(fy + fh))
            chest_w = min(w_frame - chest_x, int(fw * 1.2))
            chest_h = min(h_frame - chest_y, int(fh * 1.5))
            
            # 确保ROI有效
            if chest_w > 20 and chest_h > 20:
                self._current_roi = (chest_x, chest_y, chest_w, chest_h)
                return self._current_roi
                
        # 没有面部信息，使用默认位置（帧下半部分中间）
        default_x = int(w_frame * 0.3)
        default_y = int(h_frame * 0.45)
        default_w = int(w_frame * 0.4)
        default_h = int(h_frame * 0.4)
        
        self._current_roi = (default_x, default_y, default_w, default_h)
        return self._current_roi
        
    def get_roi(self) -> Optional[Tuple[int, int, int, int]]:
        """
        获取当前ROI
        """
        return self._current_roi
        
    def extract_roi(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        从帧中提取ROI区域
        
        参数:
            frame: 输入帧
            
        返回:
            ROI图像
        """
        if self._current_roi is None:
            return None
            
        x, y, w, h = self._current_roi
        
        # 边界检查
        x = max(0, x)
        y = max(0, y)
        w = min(frame.shape[1] - x, w)
        h = min(frame.shape[0] - y, h)
        
        if w <= 0 or h <= 0:
            return None
            
        return frame[y:y+h, x:x+w].copy()


class MotionMagnifier:
    """
    运动放大器
    使用欧拉视频放大（Eulerian Video Magnification）技术
    放大微小的呼吸运动
    """
    
    def __init__(self,
                 amplification_factor: float = 10.0,
                 low_cutoff: float = 0.1,
                 high_cutoff: float = 0.8,
                 pyramid_levels: int = 4):
        """
        初始化运动放大器
        
        参数:
            amplification_factor: 放大因子
            low_cutoff: 低频截止（Hz）- 对应约6次/分钟
            high_cutoff: 高频截止（Hz）- 对应约48次/分钟
            pyramid_levels: 金字塔层数
        """
        self.amplification_factor = amplification_factor
        self.low_cutoff = low_cutoff
        self.high_cutoff = high_cutoff
        self.pyramid_levels = pyramid_levels
        
        # 历史帧
        self._frame_buffer: deque = deque(maxlen=30)
        self._pyramid_buffer: List[deque] = [deque(maxlen=30) for _ in range(pyramid_levels)]
        
        # 滤波状态
        self._filter_state = None
        
    def process_frame(self, gray_frame: np.ndarray) -> np.ndarray:
        """
        处理单帧，返回放大后的帧
        
        参数:
            gray_frame: 输入灰度帧
            
        返回:
            运动放大后的帧
        """
        if gray_frame is None or gray_frame.size == 0:
            return gray_frame
            
        # 转换为浮点型
        frame_float = gray_frame.astype(np.float32) / 255.0
        
        # 构建高斯金字塔
        pyramids = self._build_gaussian_pyramid(frame_float)
        
        # 简化版：只使用最底层（原始分辨率）进行差分
        # 实际EVM需要更复杂的处理
        
        # 添加到缓冲区
        self._frame_buffer.append(frame_float)
        
        # 简单运动放大：计算与历史帧的差异并放大
        if len(self._frame_buffer) >= 3:
            # 获取历史帧
            prev_prev = list(self._frame_buffer)[-3]
            prev = list(self._frame_buffer)[-2]
            current = list(self._frame_buffer)[-1]
            
            # 计算运动（光流近似）
            motion = current - prev
            
            # 放大运动
            amplified = current + motion * self.amplification_factor
            
            # 裁剪到有效范围
            amplified = np.clip(amplified, 0.0, 1.0)
            
            # 转换回8位
            result = (amplified * 255).astype(np.uint8)
        else:
            result = gray_frame
            
        return result
    
    def _build_gaussian_pyramid(self, frame: np.ndarray) -> List[np.ndarray]:
        """
        构建高斯金字塔
        """
        pyramids = [frame]
        current = frame
        
        for _ in range(self.pyramid_levels - 1):
            current = cv2.pyrDown(current)
            pyramids.append(current)
            
        return pyramids
        
    def reset(self):
        """
        重置状态
        """
        self._frame_buffer.clear()
        for buffer in self._pyramid_buffer:
            buffer.clear()


class RespirationDetector:
    """
    呼吸检测器
    通过分析胸部运动检测呼吸
    """
    
    # 正常呼吸频率范围（次/分钟）
    NORMAL_RATE_MIN = 12
    NORMAL_RATE_MAX = 20
    
    # 异常阈值
    SLOW_RATE_THRESHOLD = 10      # 低于此值为呼吸过缓
    FAST_RATE_THRESHOLD = 24      # 高于此值为呼吸急促
    APNEA_THRESHOLD_SEC = 10      # 10秒无运动视为呼吸暂停
    
    def __init__(self,
                 sampling_rate: float = 30.0,
                 window_size_seconds: float = 10.0,
                 use_motion_magnification: bool = True):
        """
        初始化呼吸检测器
        
        参数:
            sampling_rate: 采样率（FPS）
            window_size_seconds: 分析窗口大小（秒）
            use_motion_magnification: 是否使用运动放大
        """
        self.sampling_rate = sampling_rate
        self.window_size = int(window_size_seconds * sampling_rate)
        self.use_motion_magnification = use_motion_magnification
        
        # 运动放大器
        if use_motion_magnification:
            self.motion_magnifier = MotionMagnifier(
                amplification_factor=15.0,
                low_cutoff=0.1,
                high_cutoff=0.8
            )
        else:
            self.motion_magnifier = None
            
        # 信号缓冲区
        self._signal_buffer: deque = deque(maxlen=self.window_size * 3)  # 3倍窗口大小
        self._timestamps: deque = deque(maxlen=self.window_size * 3)
        
        # 相位检测
        self._phase_history: deque = deque(maxlen=100)
        self._last_peak_time = 0.0
        self._last_valley_time = 0.0
        
        # 呼吸事件
        self._breath_cycles: deque = deque(maxlen=50)  # 最近50次呼吸
        self._apnea_start_time: Optional[float] = None
        
        # 历史统计
        self._rate_history_1min: deque = deque(maxlen=int(60 * sampling_rate))
        self._rate_history_5min: deque = deque(maxlen=int(300 * sampling_rate))
        
        # 当前状态
        self._current_rate = 0.0
        self._current_status = RespiratoryStatus.UNKNOWN
        self._confidence = 0.0
        
    def process_roi(self,
                    roi_gray: np.ndarray,
                    timestamp: float = None) -> Optional[RespiratoryMetrics]:
        """
        处理胸部ROI，检测呼吸
        
        参数:
            roi_gray: ROI灰度图像
            timestamp: 时间戳（秒）
            
        返回:
            呼吸测量指标
        """
        if roi_gray is None or roi_gray.size == 0:
            return None
            
        if timestamp is None:
            timestamp = time.time()
            
        # 1. 运动放大（可选）
        if self.motion_magnifier is not None:
            processed_roi = self.motion_magnifier.process_frame(roi_gray)
        else:
            processed_roi = roi_gray
            
        # 2. 提取呼吸信号
        signal = self._extract_respiratory_signal(processed_roi)
        
        # 3. 添加到缓冲区
        self._signal_buffer.append(signal)
        self._timestamps.append(timestamp)
        
        # 4. 需要足够的数据
        if len(self._signal_buffer) < self.window_size // 2:
            return RespiratoryMetrics(
                confidence=0.1,
                signal_quality=0.1
            )
            
        # 5. 分析信号
        metrics = self._analyze_signal()
        
        # 6. 更新历史
        if metrics is not None:
            self._rate_history_1min.append(metrics.respiratory_rate)
            self._rate_history_5min.append(metrics.respiratory_rate)
            
            # 计算平均
            if len(self._rate_history_1min) > 0:
                metrics.avg_rate_1min = np.mean(list(self._rate_history_1min)[-int(60 * self.sampling_rate):])
            if len(self._rate_history_5min) > 0:
                metrics.avg_rate_5min = np.mean(list(self._rate_history_5min))
                
            # 检测呼吸暂停
            self._detect_apnea(signal, timestamp)
            
        return metrics
    
    def _extract_respiratory_signal(self, roi_gray: np.ndarray) -> float:
        """
        从ROI中提取呼吸信号
        
        呼吸信号可以是：
        1. 平均亮度变化（胸部起伏导致光照变化）
        2. 运动能量（光流大小）
        3. 边缘变化
        
        返回:
            呼吸信号值
        """
        if roi_gray is None or roi_gray.size == 0:
            return 0.0
            
        # 方法1: 平均亮度
        mean_brightness = np.mean(roi_gray)
        
        # 方法2: 边缘密度
        edges = cv2.Canny(roi_gray, 30, 100)
        edge_density = np.sum(edges > 0) / roi_gray.size
        
        # 综合（主要使用亮度）
        signal = mean_brightness
        
        return signal
    
    def _analyze_signal(self) -> Optional[RespiratoryMetrics]:
        """
        分析呼吸信号
        
        返回:
            呼吸测量指标
        """
        if len(self._signal_buffer) < 10:
            return None
            
        # 获取信号
        signal = np.array(list(self._signal_buffer)[-self.window_size:])
        timestamps = np.array(list(self._timestamps)[-self.window_size:])
        
        if len(signal) < 10:
            return None
            
        # 1. 预处理：去趋势
        signal_detrended = self._detrend_signal(signal)
        
        # 2. 检测峰值（吸气峰值）和谷值（呼气谷值）
        peaks, valleys = self._detect_peaks_valleys(signal_detrended)
        
        # 3. 计算呼吸频率
        rate, confidence = self._calculate_respiratory_rate(peaks, valleys, timestamps)
        
        # 4. 估计幅度
        amplitude = self._estimate_amplitude(signal_detrended, peaks, valleys)
        
        # 5. 估计规律性
        regularity = self._estimate_regularity(peaks, valleys)
        
        # 6. 确定相位
        is_inhaling, is_exhaling, phase_progress = self._determine_phase(
            signal_detrended, peaks, valleys
        )
        
        # 7. 确定状态
        status = self._determine_status(rate, amplitude, regularity)
        
        # 8. 信号质量
        signal_quality = self._estimate_signal_quality(signal_detrended, peaks, valleys)
        
        metrics = RespiratoryMetrics(
            respiratory_rate=rate,
            respiratory_status=status,
            amplitude=amplitude,
            regularity=regularity,
            is_inhaling=is_inhaling,
            is_exhaling=is_exhaling,
            phase_progress=phase_progress,
            confidence=confidence,
            signal_quality=signal_quality
        )
        
        # 更新当前状态
        self._current_rate = rate
        self._current_status = status
        self._confidence = confidence
        
        return metrics
    
    def _detrend_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        信号去趋势
        """
        # 简单的移动平均去趋势
        if len(signal) < 5:
            return signal
            
        window = min(len(signal) // 4, 15)
        if window < 3:
            window = 3
            
        # 使用卷积进行移动平均
        kernel = np.ones(window) / window
        trend = np.convolve(signal, kernel, mode='same')
        
        detrended = signal - trend
        
        return detrended
    
    def _detect_peaks_valleys(self, signal: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        检测信号中的峰值和谷值
        """
        peaks = []
        valleys = []
        
        if len(signal) < 5:
            return peaks, valleys
            
        # 使用简单的局部极值检测
        for i in range(2, len(signal) - 2):
            # 峰值检测
            if (signal[i] > signal[i-1] and signal[i] > signal[i+1] and
                signal[i] > signal[i-2] and signal[i] > signal[i+2]):
                peaks.append(i)
                
            # 谷值检测
            if (signal[i] < signal[i-1] and signal[i] < signal[i+1] and
                signal[i] < signal[i-2] and signal[i] < signal[i+2]):
                valleys.append(i)
                
        # 过滤过于接近的峰值/谷值
        min_distance = int(self.sampling_rate * 0.5)  # 至少0.5秒间隔
        
        peaks = self._filter_close_points(peaks, min_distance)
        valleys = self._filter_close_points(valleys, min_distance)
        
        return peaks, valleys
    
    def _filter_close_points(self, points: List[int], min_distance: int) -> List[int]:
        """
        过滤过于接近的点
        """
        if not points:
            return points
            
        filtered = [points[0]]
        for point in points[1:]:
            if point - filtered[-1] >= min_distance:
                filtered.append(point)
                
        return filtered
    
    def _calculate_respiratory_rate(self,
                                     peaks: List[int],
                                     valleys: List[int],
                                     timestamps: np.ndarray) -> Tuple[float, float]:
        """
        计算呼吸频率
        
        返回:
            (呼吸频率(次/分钟), 置信度)
        """
        # 使用峰值计算
        if len(peaks) >= 2:
            # 计算峰值之间的间隔
            peak_intervals = []
            for i in range(1, len(peaks)):
                if peaks[i] < len(timestamps) and peaks[i-1] < len(timestamps):
                    interval = timestamps[peaks[i]] - timestamps[peaks[i-1]]
                    if interval > 0:
                        peak_intervals.append(interval)
                        
            if len(peak_intervals) >= 1:
                avg_interval = np.mean(peak_intervals)
                if avg_interval > 0:
                    rate = 60.0 / avg_interval
                    
                    # 限制在合理范围内
                    rate = np.clip(rate, 4.0, 60.0)
                    
                    # 置信度基于间隔数量和一致性
                    confidence = min(0.9, 0.3 + len(peak_intervals) * 0.15)
                    
                    return rate, confidence
                    
        # 使用谷值计算
        if len(valleys) >= 2:
            valley_intervals = []
            for i in range(1, len(valleys)):
                if valleys[i] < len(timestamps) and valleys[i-1] < len(timestamps):
                    interval = timestamps[valleys[i]] - timestamps[valleys[i-1]]
                    if interval > 0:
                        valley_intervals.append(interval)
                        
            if len(valley_intervals) >= 1:
                avg_interval = np.mean(valley_intervals)
                if avg_interval > 0:
                    rate = 60.0 / avg_interval
                    rate = np.clip(rate, 4.0, 60.0)
                    confidence = min(0.9, 0.2 + len(valley_intervals) * 0.15)
                    return rate, confidence
                    
        # 无法计算
        return 0.0, 0.0
    
    def _estimate_amplitude(self,
                              signal: np.ndarray,
                              peaks: List[int],
                              valleys: List[int]) -> float:
        """
        估计呼吸幅度
        """
        if not peaks or not valleys:
            return 0.0
            
        # 计算峰值和谷值之间的平均差异
        amplitudes = []
        
        for peak in peaks:
            # 找到最近的谷值
            nearest_valley = None
            min_dist = float('inf')
            
            for valley in valleys:
                dist = abs(peak - valley)
                if dist < min_dist:
                    min_dist = dist
                    nearest_valley = valley
                    
            if nearest_valley is not None and min_dist < len(signal) // 4:
                if peak < len(signal) and nearest_valley < len(signal):
                    amp = abs(signal[peak] - signal[nearest_valley])
                    amplitudes.append(amp)
                    
        if amplitudes:
            return float(np.mean(amplitudes))
            
        return 0.0
    
    def _estimate_regularity(self,
                               peaks: List[int],
                               valleys: List[int]) -> float:
        """
        估计呼吸规律性
        """
        if len(peaks) < 3:
            return 0.5  # 中性值
            
        # 计算峰值间隔的变异系数
        intervals = np.diff(peaks)
        if len(intervals) < 2:
            return 0.5
            
        mean_interval = np.mean(intervals)
        std_interval = np.std(intervals)
        
        if mean_interval == 0:
            return 0.0
            
        # 变异系数 = 标准差 / 均值
        cv = std_interval / mean_interval
        
        # 转换为规律性评分（0.0-1.0）
        # cv越小越规律
        regularity = np.exp(-cv * 2.0)
        
        return float(np.clip(regularity, 0.0, 1.0))
    
    def _determine_phase(self,
                          signal: np.ndarray,
                          peaks: List[int],
                          valleys: List[int]) -> Tuple[bool, bool, float]:
        """
        确定当前呼吸相位
        """
        if len(signal) < 5:
            return False, False, 0.0
            
        # 简化：根据最近的趋势
        recent = signal[-5:]
        trend = np.mean(np.diff(recent))
        
        if trend > 0.01:
            # 上升趋势：吸气
            return True, False, 0.3
        elif trend < -0.01:
            # 下降趋势：呼气
            return False, True, 0.7
        else:
            # 平稳
            return False, False, 0.5
    
    def _determine_status(self,
                           rate: float,
                           amplitude: float,
                           regularity: float) -> RespiratoryStatus:
        """
        确定呼吸状态
        """
        if rate <= 0:
            return RespiratoryStatus.UNKNOWN
            
        # 检查呼吸暂停（在其他地方检测）
        
        if rate < self.SLOW_RATE_THRESHOLD:
            return RespiratoryStatus.SLOW
        elif rate > self.FAST_RATE_THRESHOLD:
            return RespiratoryStatus.FAST
        elif regularity < 0.3:
            return RespiratoryStatus.IRREGULAR
        elif self.NORMAL_RATE_MIN <= rate <= self.NORMAL_RATE_MAX:
            return RespiratoryStatus.NORMAL
        else:
            # 在边界附近
            return RespiratoryStatus.NORMAL if regularity > 0.5 else RespiratoryStatus.IRREGULAR
    
    def _estimate_signal_quality(self,
                                   signal: np.ndarray,
                                   peaks: List[int],
                                   valleys: List[int]) -> float:
        """
        估计信号质量
        """
        quality = 0.5
        
        # 1. 峰值数量
        if len(peaks) >= 3:
            quality += 0.2
        elif len(peaks) >= 1:
            quality += 0.1
            
        # 2. 信号方差
        signal_var = np.var(signal)
        if signal_var > 0.1:
            quality += 0.15
        elif signal_var > 0.01:
            quality += 0.05
            
        # 3. 信噪比（近似）
        if len(peaks) > 0 and len(valleys) > 0:
            quality += 0.15
            
        return float(np.clip(quality, 0.0, 1.0))
    
    def _detect_apnea(self, signal: float, timestamp: float):
        """
        检测呼吸暂停
        """
        # 简化：检测信号变化
        # 实际实现需要更复杂的检测
        
        # 记录呼吸周期（简化）
        if len(self._signal_buffer) >= 2:
            signal_change = abs(signal - list(self._signal_buffer)[-2])
            
            if signal_change > 0.5:  # 有明显变化
                if self._apnea_start_time is not None:
                    # 呼吸恢复
                    apnea_duration = timestamp - self._apnea_start_time
                    if apnea_duration >= self.APNEA_THRESHOLD_SEC:
                        # 记录一次呼吸暂停事件
                        self._breath_cycles.append({
                            'type': 'apnea',
                            'duration': apnea_duration,
                            'start_time': self._apnea_start_time,
                            'end_time': timestamp
                        })
                    self._apnea_start_time = None
            else:
                # 无变化，可能是暂停
                if self._apnea_start_time is None:
                    self._apnea_start_time = timestamp
                    
    def get_current_metrics(self) -> RespiratoryMetrics:
        """
        获取当前测量指标
        """
        return RespiratoryMetrics(
            respiratory_rate=self._current_rate,
            respiratory_status=self._current_status,
            confidence=self._confidence
        )
    
    def reset(self):
        """
        重置状态
        """
        self._signal_buffer.clear()
        self._timestamps.clear()
        self._phase_history.clear()
        self._breath_cycles.clear()
        self._rate_history_1min.clear()
        self._rate_history_5min.clear()
        
        if self.motion_magnifier:
            self.motion_magnifier.reset()
            
        self._current_rate = 0.0
        self._current_status = RespiratoryStatus.UNKNOWN
        self._confidence = 0.0
        self._apnea_start_time = None


class VitalSignsMonitor:
    """
    生命体征监测器（综合版）
    整合呼吸监测和其他生命体征
    """
    
    # 正常呼吸频率范围（成人休息时）
    NORMAL_RATE_MIN = 12
    NORMAL_RATE_MAX = 20
    
    # 报警阈值
    ALARM_RATE_CRITICAL_LOW = 8     # 低于此值：危险
    ALARM_RATE_CRITICAL_HIGH = 30    # 高于此值：危险
    ALARM_APNEA_SECONDS = 10         # 10秒无呼吸：呼吸暂停
    
    def __init__(self,
                 sampling_rate: float = 30.0,
                 use_motion_magnification: bool = True):
        """
        初始化生命体征监测器
        
        参数:
            sampling_rate: 采样率
            use_motion_magnification: 是否使用运动放大
        """
        self.sampling_rate = sampling_rate
        
        # 子模块
        self.chest_tracker = ChestROITracker()
        self.respiration_detector = RespirationDetector(
            sampling_rate=sampling_rate,
            use_motion_magnification=use_motion_magnification
        )
        
        # 当前状态
        self._current_metrics: Optional[RespiratoryMetrics] = None
        self._alarm_level = 0
        self._alarm_message = ""
        
        # 历史记录
        self._metrics_history: deque = deque(maxlen=300)  # 5分钟@30fps
        
        # 报警回调
        self._alarm_callbacks: List = []
        
    def process_frame(self,
                       frame: np.ndarray,
                       face_box: Optional[Tuple[int, int, int, int]] = None) -> Dict:
        """
        处理单帧
        
        参数:
            frame: 输入帧（BGR）
            face_box: 面部边界框 (x, y, w, h)
            
        返回:
            处理结果字典
        """
        result = {
            'respiratory_rate': 0.0,
            'respiratory_status': RespiratoryStatus.UNKNOWN,
            'amplitude': 0.0,
            'regularity': 0.0,
            'is_inhaling': False,
            'is_exhaling': False,
            'confidence': 0.0,
            'signal_quality': 0.0,
            'alarm_level': 0,
            'alarm_message': "",
            'chest_roi': None,
            'avg_rate_1min': 0.0,
            'avg_rate_5min': 0.0
        }
        
        if frame is None or frame.size == 0:
            return result
            
        # 1. 检测/更新胸部ROI
        chest_roi = self.chest_tracker.detect_chest_roi(frame, face_box)
        result['chest_roi'] = chest_roi
        
        # 2. 提取ROI
        roi_bgr = self.chest_tracker.extract_roi(frame)
        if roi_bgr is None or roi_bgr.size == 0:
            return result
            
        # 3. 转换为灰度
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        
        # 4. 检测呼吸
        timestamp = time.time()
        metrics = self.respiration_detector.process_roi(roi_gray, timestamp)
        
        if metrics is None:
            return result
            
        # 5. 保存结果
        self._current_metrics = metrics
        self._metrics_history.append({
            'timestamp': timestamp,
            'metrics': metrics
        })
        
        # 6. 检查报警
        self._check_alarm(metrics)
        
        # 7. 填充结果
        result.update({
            'respiratory_rate': metrics.respiratory_rate,
            'respiratory_status': metrics.respiratory_status,
            'amplitude': metrics.amplitude,
            'regularity': metrics.regularity,
            'is_inhaling': metrics.is_inhaling,
            'is_exhaling': metrics.is_exhaling,
            'confidence': metrics.confidence,
            'signal_quality': metrics.signal_quality,
            'alarm_level': self._alarm_level,
            'alarm_message': self._alarm_message,
            'avg_rate_1min': metrics.avg_rate_1min,
            'avg_rate_5min': metrics.avg_rate_5min
        })
        
        return result
    
    def _check_alarm(self, metrics: RespiratoryMetrics):
        """
        检查是否需要报警
        """
        self._alarm_level = 0
        self._alarm_message = ""
        
        if metrics.confidence < 0.3:
            return  # 置信度太低，不报警
            
        rate = metrics.respiratory_rate
        status = metrics.respiratory_status
        
        # 呼吸暂停
        if status == RespiratoryStatus.APNEA:
            self._alarm_level = 3
            self._alarm_message = "警告：检测到呼吸暂停！"
            self._trigger_alarm_callbacks()
            return
            
        # 呼吸过缓（危险）
        if rate <= self.ALARM_RATE_CRITICAL_LOW and rate > 0:
            self._alarm_level = 2
            self._alarm_message = f"警告：呼吸过缓 ({rate:.0f}次/分钟)"
            self._trigger_alarm_callbacks()
            return
            
        # 呼吸急促（危险）
        if rate >= self.ALARM_RATE_CRITICAL_HIGH:
            self._alarm_level = 2
            self._alarm_message = f"警告：呼吸急促 ({rate:.0f}次/分钟)"
            self._trigger_alarm_callbacks()
            return
            
        # 呼吸过缓（轻度）
        if status == RespiratoryStatus.SLOW:
            self._alarm_level = 1
            self._alarm_message = f"注意：呼吸偏慢 ({rate:.0f}次/分钟)"
            return
            
        # 呼吸急促（轻度）
        if status == RespiratoryStatus.FAST:
            self._alarm_level = 1
            self._alarm_message = f"注意：呼吸偏快 ({rate:.0f}次/分钟)"
            return
            
        # 呼吸不规则
        if status == RespiratoryStatus.IRREGULAR and metrics.regularity < 0.3:
            self._alarm_level = 1
            self._alarm_message = "注意：呼吸节律不规则"
            return
            
    def _trigger_alarm_callbacks(self):
        """
        触发报警回调
        """
        for callback in self._alarm_callbacks:
            try:
                callback(self._alarm_level, self._alarm_message)
            except Exception as e:
                print(f"[生命体征] 报警回调异常: {e}")
                
    def on_alarm(self, callback):
        """
        注册报警回调
        
        参数:
            callback: 回调函数，接收 (alarm_level, message)
        """
        self._alarm_callbacks.append(callback)
        
    def get_status_report(self) -> str:
        """
        获取状态报告
        """
        if self._current_metrics is None:
            return "生命体征监测：未检测到有效信号"
            
        m = self._current_metrics
        
        status_text = {
            RespiratoryStatus.UNKNOWN: '未知',
            RespiratoryStatus.NORMAL: '正常',
            RespiratoryStatus.SLOW: '过缓',
            RespiratoryStatus.FAST: '急促',
            RespiratoryStatus.IRREGULAR: '不规则',
            RespiratoryStatus.APNEA: '暂停',
            RespiratoryStatus.HYPOPNEA: '浅慢'
        }
        
        phase_text = ""
        if m.is_inhaling:
            phase_text = " (吸气中)"
        elif m.is_exhaling:
            phase_text = " (呼气中)"
            
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║                    生命体征监测 - 呼吸                         ║
╠══════════════════════════════════════════════════════════════╣
║  呼吸频率: {m.respiratory_rate:.1f} 次/分钟{phase_text:<30}  ║
║  呼吸状态: {status_text.get(m.respiratory_status, '未知'):<35}  ║
║  1分钟平均: {m.avg_rate_1min:.1f} 次/分钟{'>':<26}  ║
║  5分钟平均: {m.avg_rate_5min:.1f} 次/分钟{'>':<26}  ║
╠══════════════════════════════════════════════════════════════╣
║  正常范围: {self.NORMAL_RATE_MIN}-{self.NORMAL_RATE_MAX} 次/分钟{'>':<25}  ║
║  信号质量: {m.signal_quality:.0%}{'>':<33}  ║
║  检测置信度: {m.confidence:.0%}{'>':<31}  ║
╠══════════════════════════════════════════════════════════════╣
"""
        
        if self._alarm_level > 0:
            alarm_color = "⚠️" if self._alarm_level == 1 else "🚨"
            report += f"║  {alarm_color} {self._alarm_message:<50}  ║\n"
            
        report += "╚══════════════════════════════════════════════════════════════╝"
        
        return report


class RespirationVisualizer:
    """
    呼吸监测可视化器
    """
    
    @staticmethod
    def draw_on_frame(frame: np.ndarray,
                      result: Dict,
                      position: Tuple[int, int] = (10, 150)) -> np.ndarray:
        """
        在帧上绘制呼吸监测结果
        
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
        cv2.putText(display_frame, "【生命体征监测】",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += line_height
        
        # 置信度检查
        confidence = result.get('confidence', 0.0)
        signal_quality = result.get('signal_quality', 0.0)
        
        if confidence < 0.3:
            cv2.putText(display_frame, "信号质量不足，请调整坐姿",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (128, 128, 128), 1)
            return display_frame
            
        # 呼吸频率
        rate = result.get('respiratory_rate', 0.0)
        status = result.get('respiratory_status', RespiratoryStatus.UNKNOWN)
        
        status_text = {
            RespiratoryStatus.UNKNOWN: '未知',
            RespiratoryStatus.NORMAL: '正常',
            RespiratoryStatus.SLOW: '过缓',
            RespiratoryStatus.FAST: '急促',
            RespiratoryStatus.IRREGULAR: '不规则',
            RespiratoryStatus.APNEA: '暂停',
            RespiratoryStatus.HYPOPNEA: '浅慢'
        }
        
        status_color = {
            RespiratoryStatus.UNKNOWN: (128, 128, 128),
            RespiratoryStatus.NORMAL: (0, 255, 0),
            RespiratoryStatus.SLOW: (0, 255, 255),
            RespiratoryStatus.FAST: (0, 165, 255),
            RespiratoryStatus.IRREGULAR: (0, 165, 255),
            RespiratoryStatus.APNEA: (0, 0, 255),
            RespiratoryStatus.HYPOPNEA: (0, 165, 255)
        }
        
        color = status_color.get(status, (128, 128, 128))
        
        cv2.putText(display_frame, f"呼吸: {rate:.1f} 次/分钟",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += line_height
        
        cv2.putText(display_frame, f"状态: {status_text.get(status, '未知')}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        y += line_height
        
        # 相位指示
        is_inhaling = result.get('is_inhaling', False)
        is_exhaling = result.get('is_exhaling', False)
        
        if is_inhaling:
            phase_text = "← 吸气"
            phase_color = (0, 255, 255)
        elif is_exhaling:
            phase_text = "→ 呼气"
            phase_color = (0, 165, 255)
        else:
            phase_text = ""
            phase_color = (128, 128, 128)
            
        if phase_text:
            cv2.putText(display_frame, phase_text,
                       (x + 150, y - line_height),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, phase_color, 1)
                       
        # 平均
        avg_1min = result.get('avg_rate_1min', 0.0)
        avg_5min = result.get('avg_rate_5min', 0.0)
        
        if avg_1min > 0:
            cv2.putText(display_frame, f"1分钟平均: {avg_1min:.1f}",
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y += line_height - 5
            
        # 信号质量
        cv2.putText(display_frame, f"信号质量: {signal_quality:.0%} | 置信度: {confidence:.0%}",
                   (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        y += line_height
        
        # 报警
        alarm_level = result.get('alarm_level', 0)
        alarm_message = result.get('alarm_message', '')
        
        if alarm_level > 0 and alarm_message:
            alarm_color = (0, 255, 255) if alarm_level == 1 else (0, 0, 255)
            cv2.putText(display_frame, alarm_message,
                       (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, alarm_color, 2)
            y += line_height
            
        # 绘制胸部ROI（如果有）
        chest_roi = result.get('chest_roi')
        if chest_roi is not None:
            rx, ry, rw, rh = chest_roi
            
            # 根据信号质量调整颜色
            if signal_quality > 0.6:
                roi_color = (0, 255, 0)
            elif signal_quality > 0.3:
                roi_color = (0, 255, 255)
            else:
                roi_color = (128, 128, 128)
                
            cv2.rectangle(display_frame, (rx, ry), (rx + rw, ry + rh), roi_color, 2)
            cv2.putText(display_frame, "胸部ROI",
                       (rx, ry - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, roi_color, 1)
                       
        return display_frame
