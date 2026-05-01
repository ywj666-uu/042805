"""
动态降频保护策略模块
Dynamic Frequency Scaling Protection Module

针对长春5月昼夜温差环境设计：
- 白天：温度较高，需要散热保护
- 夜晚：温度较低，可能影响电池性能
- 极端温差：可能导致硬件应力问题

核心功能：
1. 温度传感器驱动（支持多种硬件和模拟模式）
2. 动态降频策略（基于温度阈值）
3. 性能模式管理（高性能/平衡/省电）
4. 热保护机制（高温降频、超温关机）
5. 长春地域特定优化
"""

import os
import sys
import time
import json
import threading
import warnings
from typing import Dict, Optional, Tuple, List, Any, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from datetime import datetime
import numpy as np

# 尝试导入系统传感器库
try:
    # Linux系统温度传感器
    import os as os_module
    SENSOR_LINUX_AVAILABLE = True
except ImportError:
    SENSOR_LINUX_AVAILABLE = False

try:
    # Windows系统WMI（如果可用）
    import wmi
    SENSOR_WINDOWS_AVAILABLE = True
except ImportError:
    SENSOR_WINDOWS_AVAILABLE = False


class ThermalZone(Enum):
    """
    热区域类型
    """
    SOC = 'soc'                    # 系统级芯片
    CPU = 'cpu'                    # 中央处理器
    GPU = 'gpu'                    # 图形处理器
    NPU = 'npu'                    # 神经网络处理器（昇腾达芬奇核）
    BPU = 'bpu'                    # 神经网络处理器（地平线BPU）
    DDR = 'ddr'                    # 内存
    PMIC = 'pmic'                  # 电源管理芯片
    BATTERY = 'battery'            # 电池
    AMBIENT = 'ambient'            # 环境温度


class PerformanceMode(Enum):
    """
    性能模式
    """
    PERFORMANCE = 'performance'    # 高性能模式
    BALANCED = 'balanced'          # 平衡模式
    POWERSAVE = 'powersave'        # 省电模式
    THROTTLED = 'throttled'        # 降频模式
    CRITICAL = 'critical'          # 临界模式


class ProtectionAction(Enum):
    """
    保护动作
    """
    NORMAL = 'normal'              # 正常运行
    REDUCE_FREQ = 'reduce_freq'    # 降低频率
    REDUCE_CORES = 'reduce_cores'  # 减少核心数
    LIMIT_INFERENCE = 'limit_inference'  # 限制推理帧率
    SHUTDOWN = 'shutdown'          # 关机保护
    EMERGENCY = 'emergency'        # 紧急保护


@dataclass
class TemperatureReading:
    """
    温度读数
    """
    zone: ThermalZone = ThermalZone.SOC
    temperature_celsius: float = 0.0
    timestamp: float = 0.0
    sensor_name: str = ''


@dataclass
class ThermalStatus:
    """
    热状态
    """
    zone: ThermalZone = ThermalZone.SOC
    current_temp: float = 0.0
    average_temp: float = 0.0
    max_temp: float = 0.0
    temp_trend: float = 0.0  # 温度变化趋势 (度/秒)
    performance_mode: PerformanceMode = PerformanceMode.BALANCED
    protection_level: int = 0
    is_throttling: bool = False
    warning_message: str = ''


@dataclass
class ProtectionState:
    """
    保护状态
    """
    timestamp: float = 0.0
    action: ProtectionAction = ProtectionAction.NORMAL
    current_temp: float = 0.0
    target_fps: float = 30.0
    actual_fps: float = 0.0
    frequency_percent: float = 100.0
    core_count: int = 0
    reason: str = ''


class ChangchunThermalProfile:
    """
    长春地域温度特性配置
    针对长春5月昼夜温差的优化
    
    长春5月气候特点：
    - 平均气温：8-20℃
    - 昼夜温差：可达15℃
    - 极端低温：可能接近0℃
    - 极端高温：可能超过30℃
    """
    
    # 季节配置
    SEASON_PROFILES = {
        'winter': {
            'name': '冬季',
            'months': [11, 12, 1, 2, 3],
            'typical_low': -20.0,
            'typical_high': -5.0,
            'battery_cold_threshold': -10.0,  # 电池低温阈值
            'need_heating': True
        },
        'spring': {
            'name': '春季',
            'months': [4, 5],
            'typical_low': 5.0,
            'typical_high': 20.0,
            'battery_cold_threshold': 0.0,
            'need_heating': False
        },
        'summer': {
            'name': '夏季',
            'months': [6, 7, 8],
            'typical_low': 20.0,
            'typical_high': 30.0,
            'battery_cold_threshold': 15.0,
            'need_heating': False
        },
        'autumn': {
            'name': '秋季',
            'months': [9, 10],
            'typical_low': 5.0,
            'typical_high': 15.0,
            'battery_cold_threshold': 0.0,
            'need_heating': False
        }
    }
    
    # 5月特定配置（目标月份）
    MAY_SPECIFIC = {
        'daytime_start_hour': 5,    # 日出开始
        'daytime_end_hour': 19,     # 日落结束
        'typical_day_temp': 20.0,
        'typical_night_temp': 5.0,
        'max_temp_diff': 15.0,      # 最大昼夜温差
        'extreme_low': 0.0,         # 极端低温
        'extreme_high': 32.0,       # 极端高温
    }


class TemperatureSensor:
    """
    温度传感器接口
    支持多种硬件和模拟模式
    """
    
    def __init__(self,
                 use_simulation: bool = True,
                 simulation_profile: str = 'changchun_may'):
        """
        初始化温度传感器
        
        参数:
            use_simulation: 是否使用模拟模式
            simulation_profile: 模拟配置文件
        """
        self.use_simulation = use_simulation
        self.simulation_profile = simulation_profile
        self._sensors: Dict[ThermalZone, Any] = {}
        self._last_readings: Dict[ThermalZone, TemperatureReading] = {}
        
        # 初始化传感器
        if use_simulation:
            self._init_simulation_sensors()
            print(f"[温度传感器] 模拟模式已启用，配置: {simulation_profile}")
        else:
            self._init_hardware_sensors()
    
    def _init_simulation_sensors(self):
        """
        初始化模拟传感器
        """
        self._sensors = {
            ThermalZone.SOC: {'type': 'sim', 'base_temp': 45.0},
            ThermalZone.CPU: {'type': 'sim', 'base_temp': 40.0},
            ThermalZone.NPU: {'type': 'sim', 'base_temp': 50.0},  # 昇腾达芬奇核
            ThermalZone.BPU: {'type': 'sim', 'base_temp': 52.0},  # 地平线BPU
            ThermalZone.DDR: {'type': 'sim', 'base_temp': 35.0},
            ThermalZone.BATTERY: {'type': 'sim', 'base_temp': 25.0},
            ThermalZone.AMBIENT: {'type': 'sim', 'base_temp': 20.0},
        }
        
        # 初始化读数
        for zone in self._sensors:
            self._last_readings[zone] = TemperatureReading(
                zone=zone,
                temperature_celsius=self._sensors[zone]['base_temp'],
                timestamp=time.time(),
                sensor_name=f'sim_{zone.value}'
            )
    
    def _init_hardware_sensors(self):
        """
        初始化硬件传感器
        """
        # Linux系统
        if sys.platform.startswith('linux'):
            self._init_linux_sensors()
        
        # Windows系统
        elif sys.platform == 'win32':
            self._init_windows_sensors()
        
        else:
            print(f"[温度传感器] 未知平台，回退到模拟模式")
            self.use_simulation = True
            self._init_simulation_sensors()
    
    def _init_linux_sensors(self):
        """
        初始化Linux传感器
        通过/sys/class/thermal/thermal_zone*读取
        """
        thermal_base = '/sys/class/thermal'
        
        if not os.path.exists(thermal_base):
            print(f"[温度传感器] Linux thermal子系统不可用")
            self.use_simulation = True
            self._init_simulation_sensors()
            return
        
        # 扫描thermal zones
        zone_count = 0
        while True:
            zone_path = os.path.join(thermal_base, f'thermal_zone{zone_count}')
            if not os.path.exists(zone_path):
                break
            
            # 读取zone类型
            type_path = os.path.join(zone_path, 'type')
            zone_type = 'unknown'
            if os.path.exists(type_path):
                with open(type_path, 'r') as f:
                    zone_type = f.read().strip().lower()
            
            # 映射到ThermalZone
            mapped_zone = self._map_zone_type(zone_type)
            
            self._sensors[mapped_zone] = {
                'type': 'linux',
                'path': zone_path,
                'zone_type': zone_type
            }
            
            zone_count += 1
        
        print(f"[温度传感器] 发现 {zone_count} 个Linux热区域")
    
    def _map_zone_type(self, zone_type: str) -> ThermalZone:
        """
        将系统zone类型映射到ThermalZone
        """
        zone_type_lower = zone_type.lower()
        
        if 'soc' in zone_type_lower:
            return ThermalZone.SOC
        elif 'cpu' in zone_type_lower:
            return ThermalZone.CPU
        elif 'gpu' in zone_type_lower:
            return ThermalZone.GPU
        elif 'npu' in zone_type_lower or 'davinci' in zone_type_lower:
            return ThermalZone.NPU
        elif 'bpu' in zone_type_lower:
            return ThermalZone.BPU
        elif 'ddr' in zone_type_lower or 'memory' in zone_type_lower:
            return ThermalZone.DDR
        elif 'battery' in zone_type_lower:
            return ThermalZone.BATTERY
        elif 'ambient' in zone_type_lower:
            return ThermalZone.AMBIENT
        
        return ThermalZone.SOC  # 默认
    
    def _init_windows_sensors(self):
        """
        初始化Windows传感器
        """
        if not SENSOR_WINDOWS_AVAILABLE:
            print(f"[温度传感器] Windows WMI不可用")
            self.use_simulation = True
            self._init_simulation_sensors()
            return
        
        try:
            # WMI获取温度
            w = wmi.WMI(namespace="root\\wmi")
            # 实际实现需要具体硬件支持
            
            # 回退到模拟
            print(f"[温度传感器] Windows温度传感器需要硬件支持，使用模拟模式")
            self.use_simulation = True
            self._init_simulation_sensors()
            
        except Exception as e:
            print(f"[温度传感器] Windows传感器初始化失败: {e}")
            self.use_simulation = True
            self._init_simulation_sensors()
    
    def read_temperature(self, zone: ThermalZone) -> TemperatureReading:
        """
        读取指定区域的温度
        
        参数:
            zone: 热区域
            
        返回:
            温度读数
        """
        if self.use_simulation:
            return self._read_simulation_temperature(zone)
        else:
            return self._read_hardware_temperature(zone)
    
    def _read_simulation_temperature(self, zone: ThermalZone) -> TemperatureReading:
        """
        模拟温度读取
        模拟长春5月昼夜温差特性
        """
        now = time.time()
        current_hour = datetime.now().hour
        
        # 获取基础温度
        base_temp = self._sensors.get(zone, {}).get('base_temp', 45.0)
        
        # 模拟长春5月昼夜温差
        may_profile = ChangchunThermalProfile.MAY_SPECIFIC
        
        # 计算日/夜因子
        if may_profile['daytime_start_hour'] <= current_hour < may_profile['daytime_end_hour']:
            # 白天：温度逐渐升高
            hour_from_sunrise = current_hour - may_profile['daytime_start_hour']
            day_duration = may_profile['daytime_end_hour'] - may_profile['daytime_start_hour']
            temp_factor = np.sin(hour_from_sunrise / day_duration * np.pi)
            
            # 白天温度
            ambient_temp = may_profile['typical_night_temp'] + \
                          temp_factor * (may_profile['typical_day_temp'] - may_profile['typical_night_temp'])
        else:
            # 夜晚：温度逐渐降低
            if current_hour >= may_profile['daytime_end_hour']:
                hour_from_sunset = current_hour - may_profile['daytime_end_hour']
            else:
                hour_from_sunset = current_hour + 24 - may_profile['daytime_end_hour']
            
            night_duration = 24 - (may_profile['daytime_end_hour'] - may_profile['daytime_start_hour'])
            temp_factor = hour_from_sunset / night_duration
            
            # 夜晚温度
            ambient_temp = may_profile['typical_day_temp'] - \
                          temp_factor * (may_profile['typical_day_temp'] - may_profile['typical_night_temp'])
        
        # 根据区域类型调整温度
        zone_multipliers = {
            ThermalZone.SOC: 1.2,
            ThermalZone.CPU: 1.1,
            ThermalZone.NPU: 1.3,   # AI芯片发热更高
            ThermalZone.BPU: 1.3,   # AI芯片发热更高
            ThermalZone.GPU: 1.25,
            ThermalZone.DDR: 1.05,
            ThermalZone.PMIC: 1.15,
            ThermalZone.BATTERY: 1.0,
            ThermalZone.AMBIENT: 1.0,
        }
        
        # 添加随机波动
        import random
        random_noise = random.uniform(-1.0, 1.0)
        
        # 模拟负载影响（如果有之前的读数）
        load_factor = 1.0
        if zone in self._last_readings:
            # 简单的温度累积模型
            time_diff = now - self._last_readings[zone].timestamp
            # 每10秒增加0.5度（模拟负载）
            load_increase = min(time_diff / 10.0 * 0.5, 5.0)
            load_factor = 1.0 + load_increase / base_temp
        
        # 计算最终温度
        if zone == ThermalZone.AMBIENT:
            final_temp = ambient_temp + random_noise
        elif zone == ThermalZone.BATTERY:
            # 电池温度接近环境
            final_temp = ambient_temp + base_temp * 0.2 + random_noise
        else:
            # 芯片温度 = 环境温度 + 基准温差 * 负载因子
            final_temp = ambient_temp + (base_temp - 25.0) * zone_multipliers.get(zone, 1.0) * load_factor + random_noise
        
        reading = TemperatureReading(
            zone=zone,
            temperature_celsius=round(final_temp, 1),
            timestamp=now,
            sensor_name=f'sim_{zone.value}'
        )
        
        self._last_readings[zone] = reading
        return reading
    
    def _read_hardware_temperature(self, zone: ThermalZone) -> TemperatureReading:
        """
        读取硬件温度
        """
        if zone not in self._sensors:
            return TemperatureReading(
                zone=zone,
                temperature_celsius=25.0,
                timestamp=time.time(),
                sensor_name='default'
            )
        
        sensor = self._sensors[zone]
        
        if sensor['type'] == 'linux':
            temp_path = os.path.join(sensor['path'], 'temp')
            if os.path.exists(temp_path):
                try:
                    with open(temp_path, 'r') as f:
                        temp_millidegree = int(f.read().strip())
                        temp_celsius = temp_millidegree / 1000.0
                        
                        reading = TemperatureReading(
                            zone=zone,
                            temperature_celsius=round(temp_celsius, 1),
                            timestamp=time.time(),
                            sensor_name=sensor['zone_type']
                        )
                        self._last_readings[zone] = reading
                        return reading
                except Exception as e:
                    print(f"[温度传感器] 读取Linux温度失败: {e}")
        
        # 回退到上次读数
        if zone in self._last_readings:
            return self._last_readings[zone]
        
        return TemperatureReading(
            zone=zone,
            temperature_celsius=25.0,
            timestamp=time.time(),
            sensor_name='fallback'
        )
    
    def read_all_zones(self) -> Dict[ThermalZone, TemperatureReading]:
        """
        读取所有热区域的温度
        """
        results = {}
        for zone in ThermalZone:
            results[zone] = self.read_temperature(zone)
        return results


class DynamicFrequencyScaling:
    """
    动态降频保护策略
    """
    
    def __init__(self,
                 target_fps: float = 30.0,
                 use_simulation: bool = True):
        """
        初始化动态降频保护
        
        参数:
            target_fps: 目标帧率
            use_simulation: 是否使用模拟模式
        """
        self.target_fps = target_fps
        self.use_simulation = use_simulation
        
        # 温度传感器
        self.sensor = TemperatureSensor(use_simulation=use_simulation)
        
        # 温度历史（用于计算趋势）
        self._temp_history: Dict[ThermalZone, deque] = {}
        for zone in ThermalZone:
            self._temp_history[zone] = deque(maxlen=50)
        
        # 保护状态历史
        self._protection_history: deque = deque(maxlen=100)
        
        # 当前状态
        self._current_mode: PerformanceMode = PerformanceMode.BALANCED
        self._current_action: ProtectionAction = ProtectionAction.NORMAL
        self._current_frequency_percent: float = 100.0
        self._current_core_count: int = self._get_max_cores()
        
        # 保护等级配置
        self._protection_levels = self._init_protection_levels()
        
        # 长春地域特定配置
        self._changchun_profile = ChangchunThermalProfile()
        
        print(f"[动态降频保护] 初始化完成")
        print(f"[动态降频保护] 目标帧率: {target_fps} FPS")
        print(f"[动态降频保护] 模拟模式: {use_simulation}")
    
    def _get_max_cores(self) -> int:
        """
        获取最大核心数
        """
        try:
            import multiprocessing
            return multiprocessing.cpu_count()
        except:
            return 4
    
    def _init_protection_levels(self) -> List[Dict]:
        """
        初始化保护等级配置
        基于温度阈值的分级保护策略
        """
        return [
            # Level 0: 正常
            {
                'level': 0,
                'name': 'NORMAL',
                'temp_threshold': 65.0,
                'action': ProtectionAction.NORMAL,
                'frequency_percent': 100.0,
                'fps_limit': self.target_fps,
                'description': '正常运行'
            },
            # Level 1: 轻度降频
            {
                'level': 1,
                'name': 'MILD_THROTTLE',
                'temp_threshold': 75.0,
                'action': ProtectionAction.REDUCE_FREQ,
                'frequency_percent': 80.0,
                'fps_limit': 25.0,
                'description': '轻度降频，保护芯片'
            },
            # Level 2: 中度降频
            {
                'level': 2,
                'name': 'MODERATE_THROTTLE',
                'temp_threshold': 85.0,
                'action': ProtectionAction.REDUCE_CORES,
                'frequency_percent': 60.0,
                'fps_limit': 20.0,
                'description': '中度降频，减少核心'
            },
            # Level 3: 重度降频
            {
                'level': 3,
                'name': 'SEVERE_THROTTLE',
                'temp_threshold': 95.0,
                'action': ProtectionAction.LIMIT_INFERENCE,
                'frequency_percent': 40.0,
                'fps_limit': 10.0,
                'description': '重度降频，限制推理'
            },
            # Level 4: 临界保护
            {
                'level': 4,
                'name': 'CRITICAL',
                'temp_threshold': 105.0,
                'action': ProtectionAction.CRITICAL,
                'frequency_percent': 20.0,
                'fps_limit': 5.0,
                'description': '临界保护，接近关机'
            },
            # Level 5: 紧急保护
            {
                'level': 5,
                'name': 'EMERGENCY',
                'temp_threshold': 115.0,
                'action': ProtectionAction.SHUTDOWN,
                'frequency_percent': 0.0,
                'fps_limit': 0.0,
                'description': '紧急保护，建议关机'
            }
        ]
    
    def get_thermal_status(self, zone: ThermalZone = ThermalZone.SOC) -> ThermalStatus:
        """
        获取热状态
        
        参数:
            zone: 热区域
            
        返回:
            热状态
        """
        # 读取当前温度
        reading = self.sensor.read_temperature(zone)
        current_temp = reading.temperature_celsius
        
        # 添加到历史
        self._temp_history[zone].append((time.time(), current_temp))
        
        # 计算统计
        temps = [t for _, t in self._temp_history[zone]]
        avg_temp = np.mean(temps) if temps else current_temp
        max_temp = np.max(temps) if temps else current_temp
        
        # 计算温度趋势
        temp_trend = 0.0
        if len(temps) >= 10:
            # 最近10秒的变化
            recent_temps = list(self._temp_history[zone])[-10:]
            if len(recent_temps) >= 2:
                time_diff = recent_temps[-1][0] - recent_temps[0][0]
                if time_diff > 0:
                    temp_trend = (recent_temps[-1][1] - recent_temps[0][1]) / time_diff
        
        # 确定保护等级
        protection_level = 0
        for level in reversed(self._protection_levels):
            if current_temp >= level['temp_threshold']:
                protection_level = level['level']
                break
        
        # 确定性能模式
        if protection_level == 0:
            if current_temp < 50.0:
                mode = PerformanceMode.PERFORMANCE
            elif current_temp < 60.0:
                mode = PerformanceMode.BALANCED
            else:
                mode = PerformanceMode.POWERSAVE
        elif protection_level <= 2:
            mode = PerformanceMode.THROTTLED
        else:
            mode = PerformanceMode.CRITICAL
        
        # 生成警告消息
        warning_msg = ''
        if protection_level >= 1:
            level_info = self._protection_levels[protection_level]
            warning_msg = f"温度过高: {current_temp:.1f}°C, {level_info['description']}"
        
        return ThermalStatus(
            zone=zone,
            current_temp=current_temp,
            average_temp=avg_temp,
            max_temp=max_temp,
            temp_trend=temp_trend,
            performance_mode=mode,
            protection_level=protection_level,
            is_throttling=protection_level > 0,
            warning_message=warning_msg
        )
    
    def evaluate_protection(self,
                             primary_zone: ThermalZone = ThermalZone.SOC,
                             secondary_zones: List[ThermalZone] = None) -> ProtectionState:
        """
        评估保护状态
        
        参数:
            primary_zone: 主热区域（通常是SOC或AI处理器）
            secondary_zones: 次要热区域
            
        返回:
            保护状态
        """
        if secondary_zones is None:
            secondary_zones = [ThermalZone.CPU, ThermalZone.NPU, ThermalZone.BPU]
        
        # 获取所有区域的状态
        all_statuses: Dict[ThermalZone, ThermalStatus] = {}
        
        # 主区域
        primary_status = self.get_thermal_status(primary_zone)
        all_statuses[primary_zone] = primary_status
        
        # 次要区域
        for zone in secondary_zones:
            all_statuses[zone] = self.get_thermal_status(zone)
        
        # 确定最严格的保护等级
        max_level = 0
        hottest_zone = primary_zone
        hottest_temp = primary_status.current_temp
        
        for zone, status in all_statuses.items():
            if status.protection_level > max_level:
                max_level = status.protection_level
            if status.current_temp > hottest_temp:
                hottest_temp = status.current_temp
                hottest_zone = zone
        
        # 获取保护配置
        protection_config = self._protection_levels[max_level]
        
        # 应用长春地域特定优化
        freq_adjustment = self._apply_changchun_adjustment()
        adjusted_freq = protection_config['frequency_percent'] * freq_adjustment
        
        # 应用温度趋势加速
        # 如果温度快速上升，需要更激进的保护
        primary_status = all_statuses[primary_zone]
        if primary_status.temp_trend > 0.5:  # 每秒上升超过0.5度
            # 提前降低一个等级
            adjusted_freq *= 0.9
        
        # 记录状态
        state = ProtectionState(
            timestamp=time.time(),
            action=protection_config['action'],
            current_temp=hottest_temp,
            target_fps=protection_config['fps_limit'],
            actual_fps=0.0,  # 由外部更新
            frequency_percent=min(adjusted_freq, 100.0),
            core_count=self._calculate_core_count(protection_config),
            reason=f"Hottest zone: {hottest_zone.value}, {protection_config['description']}"
        )
        
        self._protection_history.append(state)
        self._current_action = state.action
        self._current_frequency_percent = state.frequency_percent
        
        return state
    
    def _apply_changchun_adjustment(self) -> float:
        """
        应用长春地域特定调整
        针对5月昼夜温差的优化
        
        返回:
            频率调整因子
        """
        current_month = datetime.now().month
        current_hour = datetime.now().hour
        
        may_profile = ChangchunThermalProfile.MAY_SPECIFIC
        
        # 检查是否是5月
        if current_month == 5:
            # 5月特殊处理
            
            # 夜间低温保护
            if current_hour < may_profile['daytime_start_hour'] or \
               current_hour >= may_profile['daytime_end_hour']:
                # 夜晚：温度低，可以稍微激进一点
                # 但要注意电池低温
                return 1.05  # 允许5%的额外频率
            
            # 白天高温保护
            if current_hour >= 12 and current_hour <= 16:
                # 正午：温度最高，需要更保守
                return 0.95  # 减少5%
            
            # 昼夜交替期
            if (current_hour >= 4 and current_hour <= 7) or \
               (current_hour >= 17 and current_hour <= 20):
                # 温度快速变化期
                return 1.0
        
        # 检查是否是冬季
        winter_profile = ChangchunThermalProfile.SEASON_PROFILES['winter']
        if current_month in winter_profile['months']:
            # 冬季：低温可能影响电池
            # 但AI芯片本身发热会帮助保温
            return 1.02
        
        return 1.0
    
    def _calculate_core_count(self, protection_config: Dict) -> int:
        """
        根据保护等级计算可用核心数
        """
        max_cores = self._current_core_count
        
        if protection_config['action'] == ProtectionAction.REDUCE_CORES:
            return max(1, int(max_cores * 0.5))
        elif protection_config['action'] == ProtectionAction.LIMIT_INFERENCE:
            return max(1, int(max_cores * 0.3))
        elif protection_config['action'] in [ProtectionAction.CRITICAL, ProtectionAction.SHUTDOWN]:
            return 1
        
        return max_cores
    
    def get_inference_parameters(self) -> Dict[str, Any]:
        """
        获取推理参数（供外部调用）
        
        返回:
            包含帧率限制、频率百分比等的字典
        """
        # 获取最新状态
        state = self.evaluate_protection()
        
        return {
            'target_fps': state.target_fps,
            'frequency_percent': state.frequency_percent,
            'core_count': state.core_count,
            'action': state.action.value,
            'current_temp': state.current_temp,
            'should_throttle': state.action != ProtectionAction.NORMAL,
            'is_critical': state.action in [ProtectionAction.CRITICAL, ProtectionAction.SHUTDOWN],
            'reason': state.reason
        }
    
    def wait_for_thermal_throttle(self, actual_fps: float = 0.0):
        """
        等待热降频周期（在推理循环中调用）
        
        参数:
            actual_fps: 实际帧率
        """
        params = self.get_inference_parameters()
        
        if params['should_throttle']:
            # 计算需要的等待时间
            # 目标是将帧率限制在target_fps
            
            if params['target_fps'] > 0:
                target_interval = 1.0 / params['target_fps']
                # 实际已用时间需要在外部跟踪
                # 这里简单返回建议的延迟
                
                # 模拟等待（实际应用中需要结合实际推理时间）
                if params['action'] == ProtectionAction.CRITICAL:
                    # 临界模式：更长等待
                    time.sleep(0.2)
                elif params['action'] == ProtectionAction.LIMIT_INFERENCE:
                    time.sleep(0.1)
                elif params['action'] == ProtectionAction.REDUCE_CORES:
                    time.sleep(0.05)
        
        # 更新历史中的实际FPS
        if len(self._protection_history) > 0:
            latest = self._protection_history[-1]
            if actual_fps > 0:
                latest.actual_fps = actual_fps
    
    def get_status_summary(self) -> str:
        """
        获取状态摘要（用于日志显示）
        """
        status = self.get_thermal_status()
        params = self.get_inference_parameters()
        
        lines = [
            "=" * 60,
            "动态降频保护状态摘要",
            "=" * 60,
            f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"当前温度: {status.current_temp:.1f}°C",
            f"平均温度: {status.average_temp:.1f}°C",
            f"最高温度: {status.max_temp:.1f}°C",
            f"温度趋势: {status.temp_trend:+.2f}°C/s",
            "",
            f"性能模式: {status.performance_mode.value}",
            f"保护等级: {status.protection_level}",
            f"是否降频: {'是' if status.is_throttling else '否'}",
            "",
            f"目标帧率: {params['target_fps']} FPS",
            f"频率百分比: {params['frequency_percent']:.1f}%",
            f"可用核心: {params['core_count']}",
            f"保护动作: {params['action']}",
            "",
            f"原因: {params['reason']}",
            "=" * 60
        ]
        
        if status.warning_message:
            lines.insert(-1, f"警告: {status.warning_message}")
        
        return "\n".join(lines)


# ==========================================================================
# 使用示例
# ==========================================================================

def example_usage():
    """
    使用示例
    """
    print("=" * 60)
    print("动态降频保护策略模块 - 使用示例")
    print("=" * 60)
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"目标月份: 5月（长春昼夜温差环境）")
    
    # 创建动态降频保护实例
    print("\n1. 初始化动态降频保护...")
    dfs = DynamicFrequencyScaling(
        target_fps=30.0,
        use_simulation=True
    )
    
    # 模拟一段时间的运行
    print("\n2. 模拟运行并监控温度...")
    print("-" * 60)
    
    for i in range(20):
        # 获取推理参数
        params = dfs.get_inference_parameters()
        
        # 模拟推理（实际应用中这里会有真实的推理代码）
        inference_start = time.time()
        
        # 根据频率百分比调整推理时间
        # 频率越低，模拟的推理时间越长（因为实际降频了）
        base_inference_time = 0.03  # 30ms for 33.3 FPS
        adjusted_time = base_inference_time * (100.0 / params['frequency_percent'])
        
        # 实际推理时间也受帧率限制
        if params['target_fps'] > 0:
            max_inference_time = 1.0 / params['target_fps']
            adjusted_time = min(adjusted_time, max_inference_time)
        
        # 模拟等待
        time.sleep(adjusted_time * 0.1)  # 简化模拟
        
        actual_inference_time = time.time() - inference_start
        actual_fps = 1.0 / actual_inference_time if actual_inference_time > 0 else 0
        
        # 等待热降频（如果需要）
        dfs.wait_for_thermal_throttle(actual_fps)
        
        # 打印状态
        if i % 5 == 0:
            status = dfs.get_thermal_status()
            print(f"\n循环 {i+1}:")
            print(f"  温度: {status.current_temp:.1f}°C")
            print(f"  模式: {status.performance_mode.value}")
            print(f"  降频: {'是' if status.is_throttling else '否'}")
            print(f"  目标FPS: {params['target_fps']}")
            print(f"  实际FPS: {actual_fps:.1f}")
            print(f"  频率: {params['frequency_percent']:.1f}%")
    
    # 打印最终状态摘要
    print("\n3. 最终状态摘要:")
    print(dfs.get_status_summary())
    
    print("\n" + "=" * 60)
    print("示例完成")
    print("=" * 60)


if __name__ == "__main__":
    example_usage()
