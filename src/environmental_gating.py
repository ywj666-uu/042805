"""
环境感知门控模块
Environmental Gating Module

解决长春昼夜温差大、光照变化剧烈导致的检测失效问题：
1. 实时光照传感器数据采集
2. 环境状态估计（光照、温度、时间等）
3. 动态阈值调整门控
4. 自适应模型参数调整

核心思想：
- 不同环境条件下，人的眼睛状态和检测模型的表现不同
- 根据环境动态调整阈值，提高鲁棒性
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque
import time
import os

# 导入子模块
from src.dual_spectral_input import IlluminationCondition


class EnvironmentFactor(Enum):
    """
    环境因素
    """
    ILLUMINATION = 'illumination'    # 光照
    TEMPERATURE = 'temperature'      # 温度
    TIME_OF_DAY = 'time_of_day'     # 一天中的时间
    SEASON = 'season'                # 季节
    WEATHER = 'weather'              # 天气


class TimeOfDay(Enum):
    """
    一天中的时间段
    """
    NIGHT = 'night'           # 夜间 (00:00-06:00)
    DAWN = 'dawn'             # 黎明 (06:00-08:00)
    MORNING = 'morning'       # 上午 (08:00-12:00)
    NOON = 'noon'             # 中午 (12:00-14:00)
    AFTERNOON = 'afternoon'   # 下午 (14:00-18:00)
    DUSK = 'dusk'             # 黄昏 (18:00-20:00)
    EVENING = 'evening'       # 晚间 (20:00-00:00)


@dataclass
class EnvironmentState:
    """
    环境状态
    """
    # 光照
    illumination: IlluminationCondition = IlluminationCondition.NORMAL
    illumination_score: float = 0.5  # 0.0-1.0
    
    # 温度（可选，来自传感器）
    temperature: Optional[float] = None  # 摄氏度
    
    # 时间
    time_of_day: TimeOfDay = TimeOfDay.NOON
    hour: int = 12
    
    # 环境置信度
    confidence: float = 0.5
    
    # 历史
    timestamp: float = 0.0


@dataclass
class AdaptiveThresholds:
    """
    自适应阈值
    """
    # 眼睛闭合检测
    eye_openness_threshold_closed: float = 0.30
    eye_openness_threshold_open: float = 0.60
    
    # 眨眼检测
    blink_confidence_threshold: float = 0.5
    blink_vertical_ratio_threshold: float = 2.0
    
    # PERCLOS相关
    perclos_threshold: float = 0.3
    perclos_window_size: int = 300
    
    # 疲劳检测
    fatigue_score_threshold: float = 2.0
    
    # 运动检测
    motion_intensity_threshold: float = 0.5
    
    # 光照适应
    modality_weight_visible: float = 0.5
    modality_weight_nir: float = 0.5
    
    # 调整因子
    adaptation_factor: float = 1.0  # 整体调整因子


class IlluminationSensor:
    """
    光照传感器接口
    支持：
    1. 实际硬件传感器（如BH1750）
    2. 从摄像头图像估计光照
    3. 模拟传感器（用于测试）
    """
    
    def __init__(self,
                 use_camera_estimation: bool = True,
                 sensor_type: str = 'simulated',
                 i2c_address: int = 0x23):
        """
        初始化光照传感器
        
        参数:
            use_camera_estimation: 是否使用摄像头估计光照
            sensor_type: 传感器类型 ('simulated', 'bh1750', 'tsl2561')
            i2c_address: I2C地址（硬件传感器）
        """
        self.use_camera_estimation = use_camera_estimation
        self.sensor_type = sensor_type
        self.i2c_address = i2c_address
        
        # 硬件传感器（延迟导入）
        self._hardware_sensor = None
        
        # 历史缓冲
        self._illumination_history: deque = deque(maxlen=100)
        
        # 模拟传感器参数
        self._simulated_lux = 500.0  # 初始模拟光照值（lux）
        self._last_update = time.time()
        
        print(f"[光照传感器] 初始化完成，类型: {sensor_type}")
        
    def read_lux(self) -> Optional[float]:
        """
        读取光照强度（lux）
        
        返回:
            光照强度（lux），None表示读取失败
        """
        if self.sensor_type == 'simulated':
            return self._read_simulated()
        elif self.sensor_type in ['bh1750', 'tsl2561']:
            return self._read_hardware()
        else:
            return None
            
    def _read_simulated(self) -> float:
        """
        读取模拟光照值
        根据时间模拟真实世界的光照变化
        """
        current_time = time.time()
        hour = time.localtime().tm_hour
        
        # 模拟一天中的光照变化
        # 00:00-06:00: 夜间 (10-50 lux)
        # 06:00-08:00: 黎明 (50-500 lux)
        # 08:00-12:00: 上午 (500-10,000 lux)
        # 12:00-14:00: 中午 (10,000-100,000 lux)
        # 14:00-18:00: 下午 (10,000-500 lux)
        # 18:00-20:00: 黄昏 (500-50 lux)
        # 20:00-00:00: 晚间 (50-10 lux)
        
        if 0 <= hour < 6:
            # 夜间
            base_lux = 10 + (hour / 6) * 40  # 10 -> 50
        elif 6 <= hour < 8:
            # 黎明
            base_lux = 50 + ((hour - 6) / 2) * 450  # 50 -> 500
        elif 8 <= hour < 12:
            # 上午
            base_lux = 500 + ((hour - 8) / 4) * 9500  # 500 -> 10,000
        elif 12 <= hour < 14:
            # 中午
            base_lux = 10000 + ((hour - 12) / 2) * 90000  # 10,000 -> 100,000
        elif 14 <= hour < 18:
            # 下午
            base_lux = 10000 - ((hour - 14) / 4) * 9500  # 10,000 -> 500
        elif 18 <= hour < 20:
            # 黄昏
            base_lux = 500 - ((hour - 18) / 2) * 450  # 500 -> 50
        else:
            # 晚间
            base_lux = 50 - ((hour - 20) / 4) * 40  # 50 -> 10
            
        # 添加随机波动
        noise = np.random.normal(0, base_lux * 0.05)
        self._simulated_lux = max(1.0, base_lux + noise)
        
        return self._simulated_lux
        
    def _read_hardware(self) -> Optional[float]:
        """
        读取硬件传感器
        """
        try:
            if self.sensor_type == 'bh1750':
                # BH1750光照传感器
                import smbus2
                
                if self._hardware_sensor is None:
                    self._hardware_sensor = smbus2.SMBus(1)
                    
                # 读取数据
                data = self._hardware_sensor.read_i2c_block_data(self.i2c_address, 0x20, 2)
                lux = (data[1] + (256 * data[0])) / 1.2
                return lux
                
            elif self.sensor_type == 'tsl2561':
                # TSL2561光照传感器
                # 这里简化处理
                return self._read_simulated()
                
        except Exception as e:
            print(f"[光照传感器] 硬件读取失败: {e}")
            return None
            
    def estimate_from_image(self,
                              gray_image: np.ndarray) -> Tuple[IlluminationCondition, float]:
        """
        从图像估计光照条件
        
        参数:
            gray_image: 灰度图像
            
        返回:
            (光照条件, 光照评分 0.0-1.0)
        """
        if gray_image is None or gray_image.size == 0:
            return IlluminationCondition.UNKNOWN, 0.5
            
        # 计算平均亮度
        mean_brightness = float(np.mean(gray_image))
        
        # 计算光照评分 (0.0-1.0)
        score = mean_brightness / 255.0
        
        # 判断光照条件
        if mean_brightness < 30:
            condition = IlluminationCondition.DARK
        elif mean_brightness < 70:
            condition = IlluminationCondition.LOW
        elif mean_brightness < 180:
            condition = IlluminationCondition.NORMAL
        elif mean_brightness < 230:
            condition = IlluminationCondition.BRIGHT
        else:
            condition = IlluminationCondition.EXTREME
            
        # 记录历史
        self._illumination_history.append({
            'timestamp': time.time(),
            'condition': condition.value,
            'score': score,
            'brightness': mean_brightness
        })
        
        return condition, score


class EnvironmentalGating(nn.Module):
    """
    环境感知门控
    根据环境状态动态调整模型阈值和参数
    """
    
    # 基础阈值（默认值）
    BASE_THRESHOLDS = AdaptiveThresholds(
        eye_openness_threshold_closed=0.30,
        eye_openness_threshold_open=0.60,
        blink_confidence_threshold=0.5,
        blink_vertical_ratio_threshold=2.0,
        perclos_threshold=0.3,
        perclos_window_size=300,
        fatigue_score_threshold=2.0,
        motion_intensity_threshold=0.5,
        modality_weight_visible=0.5,
        modality_weight_nir=0.5,
        adaptation_factor=1.0
    )
    
    def __init__(self,
                 # 传感器配置
                 use_illumination_sensor: bool = True,
                 use_temperature_sensor: bool = False,
                 sensor_type: str = 'simulated',
                 
                 # 自适应配置
                 adaptation_rate: float = 0.3,  # 适应速率
                 history_window: int = 100,     # 历史窗口大小
                 
                 # 设备
                 device: str = None):
        """
        初始化环境感知门控
        
        参数:
            use_illumination_sensor: 是否使用光照传感器
            use_temperature_sensor: 是否使用温度传感器
            sensor_type: 传感器类型
            adaptation_rate: 适应速率
            history_window: 历史窗口大小
            device: 计算设备
        """
        super().__init__()
        
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.adaptation_rate = adaptation_rate
        self.history_window = history_window
        
        # 传感器
        self.illumination_sensor = None
        if use_illumination_sensor:
            self.illumination_sensor = IlluminationSensor(sensor_type=sensor_type)
            
        # 历史缓冲
        self._environment_history: deque = deque(maxlen=history_window)
        self._threshold_history: deque = deque(maxlen=history_window)
        
        # 当前状态
        self._current_environment: EnvironmentState = EnvironmentState()
        self._current_thresholds: AdaptiveThresholds = AdaptiveThresholds()
        
        # 可学习的门控网络（用于深度学习环境）
        self._gating_network = None
        
        print(f"[环境感知门控] 初始化完成")
        print(f"[环境感知门控] 光照传感器: {'启用' if use_illumination_sensor else '禁用'}")
        
    def build_gating_network(self,
                              input_dim: int = 8,
                              hidden_dim: int = 64,
                              output_dim: int = 10):
        """
        构建可学习的门控网络
        
        参数:
            input_dim: 输入特征维度（环境状态编码）
            hidden_dim: 隐藏层维度
            output_dim: 输出维度（调整参数数量）
        """
        self._gating_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid()  # 输出0-1的调整因子
        ).to(self.device)
        
        print(f"[环境感知门控] 门控网络已构建，输出维度: {output_dim}")
        
    def _encode_environment(self, env_state: EnvironmentState) -> torch.Tensor:
        """
        编码环境状态为张量
        
        参数:
            env_state: 环境状态
            
        返回:
            编码张量
        """
        # 光照条件编码（one-hot）
        illumination_map = {
            IlluminationCondition.DARK: 0,
            IlluminationCondition.LOW: 1,
            IlluminationCondition.NORMAL: 2,
            IlluminationCondition.BRIGHT: 3,
            IlluminationCondition.EXTREME: 4,
            IlluminationCondition.UNKNOWN: 2
        }
        
        # 时间段编码
        time_map = {
            TimeOfDay.NIGHT: 0,
            TimeOfDay.DAWN: 1,
            TimeOfDay.MORNING: 2,
            TimeOfDay.NOON: 3,
            TimeOfDay.AFTERNOON: 4,
            TimeOfDay.DUSK: 5,
            TimeOfDay.EVENING: 6
        }
        
        # 构建特征向量
        features = [
            env_state.illumination_score,  # 光照评分
            illumination_map.get(env_state.illumination, 2) / 4.0,  # 归一化光照类型
            env_state.hour / 24.0,  # 小时
            time_map.get(env_state.time_of_day, 3) / 6.0,  # 时间段
            env_state.confidence,  # 置信度
            # 温度（如果有）
            (env_state.temperature + 20) / 60.0 if env_state.temperature is not None else 0.5
        ]
        
        return torch.tensor(features, dtype=torch.float32).to(self.device)
        
    def update_environment(self,
                            visible_image: np.ndarray = None,
                            nir_image: np.ndarray = None,
                            use_sensor: bool = True) -> EnvironmentState:
        """
        更新环境状态
        
        参数:
            visible_image: 可见光图像（可选）
            nir_image: NIR图像（可选）
            use_sensor: 是否使用传感器
            
        返回:
            环境状态
        """
        # 获取当前时间
        current_time = time.time()
        local_time = time.localtime(current_time)
        hour = local_time.tm_hour
        
        # 判断时间段
        time_of_day = self._get_time_of_day(hour)
        
        # 光照估计
        illumination = IlluminationCondition.NORMAL
        illumination_score = 0.5
        
        # 优先使用传感器
        if use_sensor and self.illumination_sensor is not None:
            lux = self.illumination_sensor.read_lux()
            if lux is not None:
                illumination, illumination_score = self._lux_to_illumination(lux)
                
        # 如果传感器不可用，使用图像估计
        if illumination == IlluminationCondition.NORMAL and visible_image is not None:
            if len(visible_image.shape) == 3:
                gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = visible_image
                
            illumination, illumination_score = self.illumination_sensor.estimate_from_image(gray)
            
        # 构建环境状态
        env_state = EnvironmentState(
            illumination=illumination,
            illumination_score=illumination_score,
            time_of_day=time_of_day,
            hour=hour,
            timestamp=current_time,
            confidence=0.8  # 默认置信度
        )
        
        # 平滑处理
        if len(self._environment_history) > 0:
            # 使用指数移动平均平滑光照评分
            prev_env = self._environment_history[-1]
            env_state.illumination_score = (
                self.adaptation_rate * env_state.illumination_score +
                (1 - self.adaptation_rate) * prev_env.illumination_score
            )
            
        # 记录历史
        self._environment_history.append(env_state)
        self._current_environment = env_state
        
        return env_state
        
    def _get_time_of_day(self, hour: int) -> TimeOfDay:
        """
        根据小时判断时间段
        """
        if 0 <= hour < 6:
            return TimeOfDay.NIGHT
        elif 6 <= hour < 8:
            return TimeOfDay.DAWN
        elif 8 <= hour < 12:
            return TimeOfDay.MORNING
        elif 12 <= hour < 14:
            return TimeOfDay.NOON
        elif 14 <= hour < 18:
            return TimeOfDay.AFTERNOON
        elif 18 <= hour < 20:
            return TimeOfDay.DUSK
        else:
            return TimeOfDay.EVENING
            
    def _lux_to_illumination(self, lux: float) -> Tuple[IlluminationCondition, float]:
        """
        将lux转换为光照条件
        
        参数:
            lux: 光照强度
            
        返回:
            (光照条件, 光照评分 0.0-1.0)
        """
        # 典型lux值：
        # 夜间: < 50 lux
        # 黄昏/黎明: 50-500 lux
        # 室内正常: 500-2,000 lux
        # 阴天室外: 2,000-10,000 lux
        # 晴天: 10,000-100,000 lux
        # 直射阳光: > 100,000 lux
        
        # 光照评分：对数刻度
        log_lux = np.log10(max(lux, 1.0))
        score = np.clip((log_lux - 1) / 5, 0.0, 1.0)  # 10lux=0, 100,000lux=1
        
        if lux < 50:
            condition = IlluminationCondition.DARK
        elif lux < 500:
            condition = IlluminationCondition.LOW
        elif lux < 5000:
            condition = IlluminationCondition.NORMAL
        elif lux < 50000:
            condition = IlluminationCondition.BRIGHT
        else:
            condition = IlluminationCondition.EXTREME
            
        return condition, score
        
    def compute_adaptive_thresholds(self,
                                      env_state: EnvironmentState = None) -> AdaptiveThresholds:
        """
        计算自适应阈值
        
        参数:
            env_state: 环境状态（可选，默认使用当前状态）
            
        返回:
            自适应阈值
        """
        if env_state is None:
            env_state = self._current_environment
            
        # 基础阈值
        thresholds = AdaptiveThresholds()
        
        # 根据光照条件调整
        # ========== 不同光照下的调整策略 ==========
        
        if env_state.illumination == IlluminationCondition.DARK:
            # 暗光环境：
            # - 人眼可能半睁（适应黑暗）
            # - 图像噪声大，需要更宽松的阈值
            thresholds.eye_openness_threshold_closed = 0.25  # 降低闭合阈值
            thresholds.eye_openness_threshold_open = 0.55    # 降低睁开阈值
            thresholds.blink_confidence_threshold = 0.6       # 提高眨眼置信度要求
            thresholds.perclos_threshold = 0.35                # 略提高PERCLOS阈值
            thresholds.modality_weight_visible = 0.7          # 暗光侧重可见光（低光增强后）
            thresholds.modality_weight_nir = 0.3
            thresholds.adaptation_factor = 0.8                 # 整体降低灵敏度
            
        elif env_state.illumination == IlluminationCondition.LOW:
            # 低光环境：
            thresholds.eye_openness_threshold_closed = 0.28
            thresholds.eye_openness_threshold_open = 0.58
            thresholds.blink_confidence_threshold = 0.55
            thresholds.modality_weight_visible = 0.6
            thresholds.modality_weight_nir = 0.4
            thresholds.adaptation_factor = 0.9
            
        elif env_state.illumination == IlluminationCondition.NORMAL:
            # 正常光照：使用默认值
            thresholds.eye_openness_threshold_closed = self.BASE_THRESHOLDS.eye_openness_threshold_closed
            thresholds.eye_openness_threshold_open = self.BASE_THRESHOLDS.eye_openness_threshold_open
            thresholds.blink_confidence_threshold = self.BASE_THRESHOLDS.blink_confidence_threshold
            thresholds.modality_weight_visible = 0.5
            thresholds.modality_weight_nir = 0.5
            thresholds.adaptation_factor = 1.0
            
        elif env_state.illumination == IlluminationCondition.BRIGHT:
            # 明亮环境：
            # - 可能眯眼（阳光刺眼）
            # - NIR更可靠
            thresholds.eye_openness_threshold_closed = 0.35  # 提高闭合阈值（可能眯眼）
            thresholds.eye_openness_threshold_open = 0.65    # 提高睁开阈值
            thresholds.blink_confidence_threshold = 0.45      # 降低眨眼置信度要求（强光下可能频繁眨眼）
            thresholds.modality_weight_visible = 0.3
            thresholds.modality_weight_nir = 0.7
            thresholds.adaptation_factor = 1.1                 # 提高灵敏度
            
        elif env_state.illumination == IlluminationCondition.EXTREME:
            # 极端强光：
            # - 可见光可能过曝
            # - 主要依赖NIR
            thresholds.eye_openness_threshold_closed = 0.40  # 进一步提高（眯眼更明显）
            thresholds.eye_openness_threshold_open = 0.70
            thresholds.blink_confidence_threshold = 0.40
            thresholds.modality_weight_visible = 0.1
            thresholds.modality_weight_nir = 0.9
            thresholds.adaptation_factor = 1.2
            
        # ========== 时间段调整 ==========
        # 夜间驾驶（20:00-06:00）：驾驶员可能更疲劳
        if env_state.time_of_day in [TimeOfDay.NIGHT, TimeOfDay.EVENING]:
            thresholds.fatigue_score_threshold = 1.5  # 降低疲劳阈值，更敏感
            thresholds.perclos_threshold = 0.25
        elif env_state.time_of_day in [TimeOfDay.DAWN, TimeOfDay.DUSK]:
            # 黎明/黄昏：过渡时期
            thresholds.fatigue_score_threshold = 1.8
        else:
            # 白天
            thresholds.fatigue_score_threshold = 2.0
            
        # 平滑处理
        if len(self._threshold_history) > 0:
            prev_thresh = self._threshold_history[-1]
            alpha = self.adaptation_rate
            
            # 对数值阈值进行平滑
            thresholds.eye_openness_threshold_closed = (
                alpha * thresholds.eye_openness_threshold_closed +
                (1 - alpha) * prev_thresh.eye_openness_threshold_closed
            )
            thresholds.eye_openness_threshold_open = (
                alpha * thresholds.eye_openness_threshold_open +
                (1 - alpha) * prev_thresh.eye_openness_threshold_open
            )
            thresholds.modality_weight_visible = (
                alpha * thresholds.modality_weight_visible +
                (1 - alpha) * prev_thresh.modality_weight_visible
            )
            thresholds.modality_weight_nir = 1.0 - thresholds.modality_weight_visible
            
        # 记录历史
        self._threshold_history.append(thresholds)
        self._current_thresholds = thresholds
        
        return thresholds
        
    def adapt_model(self,
                     model: nn.Module,
                     env_state: EnvironmentState = None) -> nn.Module:
        """
        自适应调整模型参数
        
        参数:
            model: 模型
            env_state: 环境状态
            
        返回:
            调整后的模型
        """
        if self._gating_network is None:
            # 没有门控网络，直接返回
            return model
            
        if env_state is None:
            env_state = self._current_environment
            
        # 编码环境状态
        env_encoding = self._encode_environment(env_state)
        env_encoding = env_encoding.unsqueeze(0)  # 添加批次维度
        
        # 门控网络预测调整因子
        with torch.no_grad():
            adjustment_factors = self._gating_network(env_encoding)
            
        # 这里可以根据调整因子调整模型参数
        # 例如：调整BN层的动量、Dropout率等
        
        return model
        
    def get_current_environment(self) -> EnvironmentState:
        """
        获取当前环境状态
        """
        return self._current_environment
        
    def get_current_thresholds(self) -> AdaptiveThresholds:
        """
        获取当前阈值
        """
        return self._current_thresholds
        
    def get_history_stats(self) -> Dict:
        """
        获取历史统计
        
        返回:
            统计字典
        """
        if len(self._environment_history) == 0:
            return {
                'total_samples': 0,
                'avg_illumination_score': 0.5,
                'condition_distribution': {},
                'time_distribution': {}
            }
            
        # 统计
        illumination_scores = [e.illumination_score for e in self._environment_history]
        
        # 光照条件分布
        condition_counts = {}
        for e in self._environment_history:
            cond = e.illumination.value
            condition_counts[cond] = condition_counts.get(cond, 0) + 1
            
        # 时间段分布
        time_counts = {}
        for e in self._environment_history:
            t = e.time_of_day.value
            time_counts[t] = time_counts.get(t, 0) + 1
            
        return {
            'total_samples': len(self._environment_history),
            'avg_illumination_score': float(np.mean(illumination_scores)),
            'condition_distribution': condition_counts,
            'time_distribution': time_counts
        }


class EnvironmentalDecisionMaker:
    """
    环境感知决策器
    整合环境状态和模型输出，做出最终决策
    """
    
    def __init__(self,
                 environmental_gating: EnvironmentalGating = None):
        """
        初始化决策器
        
        参数:
            environmental_gating: 环境感知门控
        """
        self.env_gating = environmental_gating if environmental_gating else EnvironmentalGating()
        
        # 决策历史
        self._decision_history: deque = deque(maxlen=100)
        
        print("[环境感知决策器] 初始化完成")
        
    def decide_eye_state(self,
                          openness: float,
                          is_blinking: bool = False,
                          blink_confidence: float = 0.0) -> Tuple[str, float]:
        """
        决策眼睛状态
        
        参数:
            openness: 睁开程度 (0.0-1.0)
            is_blinking: 是否眨眼
            blink_confidence: 眨眼置信度
            
        返回:
            (状态标签, 置信度)
        """
        thresholds = self.env_gating.get_current_thresholds()
        env_state = self.env_gating.get_current_environment()
        
        # 眨眼优先
        if is_blinking and blink_confidence > thresholds.blink_confidence_threshold:
            return 'blinking', blink_confidence
            
        # 基于睁开程度判断
        if openness < thresholds.eye_openness_threshold_closed:
            confidence = 1.0 - (openness / thresholds.eye_openness_threshold_closed)
            confidence = min(confidence * thresholds.adaptation_factor, 1.0)
            return 'closed', confidence
        elif openness > thresholds.eye_openness_threshold_open:
            confidence = (openness - thresholds.eye_openness_threshold_open) / (1.0 - thresholds.eye_openness_threshold_open)
            confidence = min(confidence * thresholds.adaptation_factor, 1.0)
            return 'open', confidence
        else:
            # 中间状态
            if openness > 0.5:
                confidence = (openness - 0.5) / (thresholds.eye_openness_threshold_open - 0.5)
                return 'partially_open', min(confidence, 0.7)
            else:
                confidence = (0.5 - openness) / (0.5 - thresholds.eye_openness_threshold_closed)
                return 'partially_closed', min(confidence, 0.7)
                
    def decide_fatigue(self,
                       perclos: float,
                       yawn_count: int,
                       head_pose_anomaly: bool,
                       eye_closed_duration: float) -> Tuple[str, float]:
        """
        决策疲劳状态
        
        参数:
            perclos: PERCLOS值
            yawn_count: 哈欠计数
            head_pose_anomaly: 头部姿态异常
            eye_closed_duration: 眼睛闭合持续时间
            
        返回:
            (疲劳等级, 置信度)
        """
        thresholds = self.env_gating.get_current_thresholds()
        
        # 计算疲劳分数
        fatigue_score = 0.0
        
        # PERCLOS贡献
        if perclos > thresholds.perclos_threshold:
            perclos_contribution = (perclos - thresholds.perclos_threshold) / (1.0 - thresholds.perclos_threshold)
            fatigue_score += perclos_contribution * 0.4
            
        # 哈欠贡献
        if yawn_count >= 3:
            fatigue_score += 0.2
        elif yawn_count >= 1:
            fatigue_score += 0.1
            
        # 头部姿态贡献
        if head_pose_anomaly:
            fatigue_score += 0.2
            
        # 闭眼持续时间贡献
        if eye_closed_duration > 2.0:
            fatigue_score += 0.2
            
        # 应用环境适应因子
        fatigue_score = fatigue_score * thresholds.adaptation_factor
        
        # 判断疲劳等级
        if fatigue_score < 0.2:
            return 'alert', 1.0 - fatigue_score
        elif fatigue_score < 0.5:
            return 'mild_fatigue', fatigue_score
        elif fatigue_score < 0.8:
            return 'moderate_fatigue', fatigue_score
        else:
            return 'severe_fatigue', min(fatigue_score, 1.0)
            
    def get_modality_weights(self) -> Tuple[float, float]:
        """
        获取模态权重
        
        返回:
            (可见光权重, NIR权重)
        """
        thresholds = self.env_gating.get_current_thresholds()
        return thresholds.modality_weight_visible, thresholds.modality_weight_nir
