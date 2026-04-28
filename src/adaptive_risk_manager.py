"""
冻雨/冰雪路面驾驶风险自适应模块（长春冬季特供）
结合天气和路面状况，自动调整疲劳预警阈值
"""

import time
import json
import os
import random
from typing import Dict, Optional, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
from collections import deque
import threading

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class RoadCondition(Enum):
    """
    路面状况枚举
    """
    DRY = 'dry'                    # 干燥路面
    WET = 'wet'                    # 湿滑路面（雨水）
    SLUSH = 'slush'                # 融雪路面
    ICE = 'ice'                    # 结冰路面
    SNOW = 'snow'                  # 积雪路面
    FROZEN_RAIN = 'frozen_rain'    # 冻雨路面（最危险）


class WeatherCondition(Enum):
    """
    天气状况枚举
    """
    CLEAR = 'clear'                # 晴朗
    CLOUDY = 'cloudy'              # 多云
    RAIN = 'rain'                  # 下雨
    SNOW = 'snow'                  # 下雪
    SLEET = 'sleet'                # 雨夹雪/冻雨
    FOG = 'fog'                    # 大雾


@dataclass
class AdaptiveThresholds:
    """
    自适应阈值配置
    """
    eye_ar_threshold: float = 0.25
    perclos_threshold: float = 0.3
    yawn_threshold: float = 0.6
    head_pose_threshold_yaw: float = 25.0
    head_pose_threshold_pitch: float = 20.0
    alarm_level1_duration: float = 3.0
    alarm_level2_duration: float = 5.0
    alarm_level3_duration: float = 10.0
    
    risk_multiplier: float = 1.0  # 风险乘数（用于调整整体敏感度）


@dataclass
class EnvironmentInfo:
    """
    环境信息
    """
    road_condition: RoadCondition = RoadCondition.DRY
    weather_condition: WeatherCondition = WeatherCondition.CLEAR
    temperature: float = 20.0      # 摄氏温度
    humidity: float = 50.0         # 相对湿度
    visibility: float = 100.0      # 能见度（公里）
    road_temperature: float = 20.0 # 路面温度
    is_night: bool = False         # 是否夜间
    is_rain_or_snow: bool = False  # 是否正在下雨/下雪
    
    timestamp: float = 0.0
    
    def risk_score(self) -> float:
        """
        计算环境风险评分（0.0 - 2.0）
        """
        score = 1.0
        
        # 路面状况
        road_scores = {
            RoadCondition.DRY: 0.0,
            RoadCondition.WET: 0.3,
            RoadCondition.SLUSH: 0.5,
            RoadCondition.SNOW: 0.6,
            RoadCondition.ICE: 0.8,
            RoadCondition.FROZEN_RAIN: 1.0
        }
        score += road_scores.get(self.road_condition, 0.0)
        
        # 天气状况
        weather_scores = {
            WeatherCondition.CLEAR: 0.0,
            WeatherCondition.CLOUDY: 0.05,
            WeatherCondition.RAIN: 0.2,
            WeatherCondition.SNOW: 0.3,
            WeatherCondition.SLEET: 0.4,
            WeatherCondition.FOG: 0.25
        }
        score += weather_scores.get(self.weather_condition, 0.0)
        
        # 夜间
        if self.is_night:
            score += 0.15
            
        # 能见度
        if self.visibility < 10:
            score += 0.2
        elif self.visibility < 5:
            score += 0.4
            
        # 低温（零下，可能结冰）
        if self.road_temperature < 0:
            score += 0.2
        elif self.road_temperature < 4:  # 可能有黑冰
            score += 0.1
            
        return min(score, 2.0)  # 最大2.0


class WeatherAPIClient:
    """
    天气API客户端
    支持从天气服务获取实时天气信息
    """
    
    def __init__(self,
                 api_key: str = None,
                 city: str = "长春",
                 language: str = "zh_cn"):
        """
        初始化天气API客户端
        
        参数:
            api_key: API密钥
            city: 城市名称
            language: 语言
        """
        self.api_key = api_key
        self.city = city
        self.language = language
        
        self._last_result: Optional[Dict] = None
        self._last_update: float = 0.0
        self._update_interval: float = 600.0  # 10分钟更新一次
        
    def fetch_weather(self) -> Optional[Dict]:
        """
        获取天气信息
        这里使用模拟数据，实际可接入真实天气API
        """
        now = time.time()
        
        # 如果距离上次更新时间较短，直接返回缓存
        if self._last_result and (now - self._last_update) < self._update_interval:
            return self._last_result
            
        if not REQUESTS_AVAILABLE or not self.api_key:
            # 使用模拟数据
            return self._get_simulated_weather()
            
        try:
            # 这里可以接入真实天气API，如和风天气、OpenWeatherMap等
            # 示例：和风天气
            # url = f"https://devapi.qweather.com/v7/weather/now?location={self.city}&key={self.api_key}"
            # response = requests.get(url, timeout=5)
            # data = response.json()
            
            # 暂时返回模拟数据
            return self._get_simulated_weather()
            
        except Exception as e:
            print(f"[天气API] 获取天气失败: {e}")
            return self._get_simulated_weather()
            
    def _get_simulated_weather(self) -> Dict:
        """
        获取模拟天气数据（长春特色）
        4月底长春可能有"倒春寒"，模拟各种天气状况
        """
        now = time.time()
        
        # 根据时间随机模拟天气
        hour = time.localtime().tm_hour
        month = time.localtime().tm_mon
        
        # 夜间判断
        is_night = hour < 6 or hour > 18
        
        # 4月底长春的温度范围
        base_temp = 15.0
        if is_night:
            base_temp -= 8.0
            
        # 随机波动
        temp_variation = random.uniform(-5, 5)
        temperature = base_temp + temp_variation
        
        # 模拟天气状况
        weather_choices = [
            (WeatherCondition.CLEAR, 0.4),
            (WeatherCondition.CLOUDY, 0.25),
            (WeatherCondition.RAIN, 0.15),
            (WeatherCondition.SNOW, 0.1 if month in [11, 12, 1, 2, 3, 4] else 0.0),
            (WeatherCondition.SLEET, 0.1 if month in [2, 3, 4, 11] else 0.0),
        ]
        
        total_weight = sum(w for _, w in weather_choices)
        r = random.random() * total_weight
        current_weight = 0
        selected_weather = WeatherCondition.CLEAR
        
        for weather, weight in weather_choices:
            current_weight += weight
            if r <= current_weight:
                selected_weather = weather
                break
                
        # 根据天气推断路面状况
        road_condition = RoadCondition.DRY
        
        if selected_weather == WeatherCondition.SLEET:
            road_condition = RoadCondition.FROZEN_RAIN
        elif selected_weather == WeatherCondition.SNOW:
            road_condition = RoadCondition.SNOW
        elif selected_weather == WeatherCondition.RAIN:
            road_condition = RoadCondition.WET
        elif temperature < 4 and temperature > -2:
            # 接近0度，可能有融雪或黑冰
            road_condition = RoadCondition.SLUSH
        elif temperature < -2:
            road_condition = RoadCondition.ICE
            
        # 能见度
        visibility = 10.0
        if selected_weather == WeatherCondition.FOG:
            visibility = 1.0
        elif selected_weather in [WeatherCondition.RAIN, WeatherCondition.SNOW]:
            visibility = 5.0
            
        # 湿度
        humidity = 50.0
        if selected_weather in [WeatherCondition.RAIN, WeatherCondition.SNOW, WeatherCondition.SLEET]:
            humidity = 85.0
        elif selected_weather == WeatherCondition.CLEAR:
            humidity = 35.0
            
        result = {
            'weather_condition': selected_weather,
            'road_condition': road_condition,
            'temperature': temperature,
            'road_temperature': temperature - 2.0,  # 路面温度通常比气温低
            'humidity': humidity,
            'visibility': visibility,
            'is_night': is_night,
            'is_rain_or_snow': selected_weather in [
                WeatherCondition.RAIN, WeatherCondition.SNOW, WeatherCondition.SLEET
            ],
            'city': self.city,
            'description': self._get_weather_description(selected_weather),
            'is_simulated': True,
            'timestamp': now
        }
        
        self._last_result = result
        self._last_update = now
        
        return result
    
    def _get_weather_description(self, weather: WeatherCondition) -> str:
        """
        获取天气描述
        """
        descriptions = {
            WeatherCondition.CLEAR: '晴朗',
            WeatherCondition.CLOUDY: '多云',
            WeatherCondition.RAIN: '下雨',
            WeatherCondition.SNOW: '下雪',
            WeatherCondition.SLEET: '冻雨/雨夹雪',
            WeatherCondition.FOG: '大雾'
        }
        return descriptions.get(weather, '未知')


class RoadSensorSimulator:
    """
    车载路面传感器模拟器
    模拟从车载传感器获取路面信息
    """
    
    def __init__(self):
        """
        初始化路面传感器模拟器
        """
        self._slipperiness: float = 0.0  # 路面滑动系数 (0.0-1.0)
        self._road_temp: float = 20.0
        self._has_ice: bool = False
        self._has_snow: bool = False
        self._has_water: bool = False
        
    def read_sensors(self) -> Dict:
        """
        读取传感器数据
        """
        now = time.time()
        
        # 模拟传感器读数
        self._slipperiness = max(0.0, min(1.0, self._slipperiness + random.uniform(-0.05, 0.05)))
        self._road_temp += random.uniform(-0.5, 0.5)
        self._road_temp = max(-20, min(30, self._road_temp))
        
        # 判断路面状况
        road_condition = RoadCondition.DRY
        
        if self._road_temp < 0 and self._has_ice:
            road_condition = RoadCondition.ICE
        elif self._road_temp < 4 and self._has_snow:
            road_condition = RoadCondition.SLUSH
        elif self._has_snow:
            road_condition = RoadCondition.SNOW
        elif self._has_water:
            road_condition = RoadCondition.WET
            
        return {
            'slipperiness': self._slipperiness,
            'road_temperature': self._road_temp,
            'road_condition': road_condition,
            'has_ice': self._has_ice,
            'has_snow': self._has_snow,
            'has_water': self._has_water,
            'timestamp': now
        }
        
    def set_conditions(self,
                       ice: bool = None,
                       snow: bool = None,
                       water: bool = None,
                       temp: float = None):
        """
        手动设置路面状况（用于测试）
        """
        if ice is not None:
            self._has_ice = ice
        if snow is not None:
            self._has_snow = snow
        if water is not None:
            self._has_water = water
        if temp is not None:
            self._road_temp = temp


class AdaptiveRiskManager:
    """
    自适应风险管理
    根据环境状况自动调整疲劳预警阈值
    """
    
    # 风险等级定义
    RISK_LEVELS = [
        {'name': '低风险', 'multiplier': 1.0, 'color': (0, 255, 0)},
        {'name': '中风险', 'multiplier': 0.9, 'color': (0, 255, 255)},
        {'name': '高风险', 'multiplier': 0.75, 'color': (0, 165, 255)},
        {'name': '极高风险', 'multiplier': 0.6, 'color': (0, 0, 255)},
    ]
    
    def __init__(self,
                 base_thresholds: AdaptiveThresholds = None,
                 weather_api: WeatherAPIClient = None,
                 road_sensor: RoadSensorSimulator = None,
                 city: str = "长春"):
        """
        初始化自适应风险管理
        
        参数:
            base_thresholds: 基础阈值配置
            weather_api: 天气API客户端
            road_sensor: 路面传感器
            city: 城市名称
        """
        self.base_thresholds = base_thresholds or AdaptiveThresholds()
        self.current_thresholds = AdaptiveThresholds()
        
        self.weather_api = weather_api or WeatherAPIClient(city=city)
        self.road_sensor = road_sensor or RoadSensorSimulator()
        
        self.environment: EnvironmentInfo = EnvironmentInfo()
        self.risk_score_history = deque(maxlen=60)
        
        self._on_threshold_change_callbacks: list = []
        self._on_risk_change_callbacks: list = []
        
        self._update_thread: Optional[threading.Thread] = None
        self._running: bool = False
        self._update_interval: float = 60.0  # 60秒更新一次
        
        print(f"[自适应风险管理] 初始化完成，城市: {city}")
        
    def start(self):
        """
        启动后台更新线程
        """
        if self._running:
            return
            
        self._running = True
        self._update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self._update_thread.start()
        print("[自适应风险管理] 后台更新线程已启动")
        
    def stop(self):
        """
        停止后台更新
        """
        self._running = False
        if self._update_thread:
            self._update_thread.join(timeout=2.0)
        print("[自适应风险管理] 已停止")
        
    def _update_loop(self):
        """
        后台更新循环
        """
        while self._running:
            try:
                self.update()
            except Exception as e:
                print(f"[自适应风险管理] 更新异常: {e}")
                
            time.sleep(self._update_interval)
            
    def update(self) -> EnvironmentInfo:
        """
        更新环境信息并计算新阈值
        
        返回:
            更新后的环境信息
        """
        # 获取天气信息
        weather_data = self.weather_api.fetch_weather()
        
        # 获取路面传感器信息
        sensor_data = self.road_sensor.read_sensors()
        
        # 合并信息
        self.environment = EnvironmentInfo(
            road_condition=sensor_data.get('road_condition', weather_data.get('road_condition', RoadCondition.DRY)),
            weather_condition=weather_data.get('weather_condition', WeatherCondition.CLEAR),
            temperature=weather_data.get('temperature', 20.0),
            humidity=weather_data.get('humidity', 50.0),
            visibility=weather_data.get('visibility', 10.0),
            road_temperature=sensor_data.get('road_temperature', weather_data.get('temperature', 20.0) - 2.0),
            is_night=weather_data.get('is_night', False),
            is_rain_or_snow=weather_data.get('is_rain_or_snow', False),
            timestamp=time.time()
        )
        
        # 计算风险评分
        risk_score = self.environment.risk_score()
        self.risk_score_history.append(risk_score)
        
        # 计算平滑后的风险评分
        avg_risk_score = sum(self.risk_score_history) / len(self.risk_score_history)
        
        # 计算阈值乘数
        # 风险评分越高，乘数越小（阈值越低，越容易触发报警）
        # 基础乘数1.0（正常），最大降低到0.5
        multiplier = max(0.5, 1.0 - (avg_risk_score - 1.0) * 0.5)
        
        # 计算新的阈值
        self._calculate_thresholds(multiplier)
        
        # 触发回调
        self._notify_callbacks()
        
        return self.environment
    
    def _calculate_thresholds(self, multiplier: float):
        """
        根据乘数计算新的阈值
        """
        # 保存旧阈值用于比较
        old_thresholds = self.current_thresholds
        
        # 基础阈值
        base = self.base_thresholds
        
        # 计算新阈值
        self.current_thresholds = AdaptiveThresholds(
            eye_ar_threshold=base.eye_ar_threshold * multiplier,
            perclos_threshold=base.perclos_threshold * multiplier,
            yawn_threshold=base.yawn_threshold * multiplier,
            head_pose_threshold_yaw=base.head_pose_threshold_yaw * multiplier,
            head_pose_threshold_pitch=base.head_pose_threshold_pitch * multiplier,
            alarm_level1_duration=base.alarm_level1_duration * multiplier,
            alarm_level2_duration=base.alarm_level2_duration * multiplier,
            alarm_level3_duration=base.alarm_level3_duration * multiplier,
            risk_multiplier=multiplier
        )
        
    def _notify_callbacks(self):
        """
        通知所有回调函数
        """
        for callback in self._on_threshold_change_callbacks:
            try:
                callback(self.current_thresholds, self.base_thresholds)
            except Exception as e:
                print(f"[自适应风险管理] 阈值变化回调异常: {e}")
                
        for callback in self._on_risk_change_callbacks:
            try:
                callback(self.environment, self.get_risk_level())
            except Exception as e:
                print(f"[自适应风险管理] 风险变化回调异常: {e}")
                
    def on_threshold_change(self, callback: Callable):
        """
        注册阈值变化回调
        
        参数:
            callback: 回调函数，接收 (new_thresholds, base_thresholds)
        """
        self._on_threshold_change_callbacks.append(callback)
        
    def on_risk_change(self, callback: Callable):
        """
        注册风险变化回调
        
        参数:
            callback: 回调函数，接收 (environment_info, risk_level)
        """
        self._on_risk_change_callbacks.append(callback)
        
    def get_risk_level(self) -> Dict:
        """
        获取当前风险等级
        """
        risk_score = self.environment.risk_score()
        
        # 根据风险评分确定等级
        if risk_score < 1.2:
            level_index = 0
        elif risk_score < 1.5:
            level_index = 1
        elif risk_score < 1.8:
            level_index = 2
        else:
            level_index = 3
            
        level = self.RISK_LEVELS[level_index].copy()
        level['index'] = level_index
        level['risk_score'] = risk_score
        
        return level
    
    def get_thresholds(self) -> AdaptiveThresholds:
        """
        获取当前阈值
        """
        return self.current_thresholds
    
    def get_environment(self) -> EnvironmentInfo:
        """
        获取环境信息
        """
        return self.environment
    
    def get_threshold_change_percentage(self) -> float:
        """
        获取阈值变化百分比（相对于基础阈值）
        
        返回:
            变化百分比，如0.8表示阈值降低到80%（更容易触发报警）
        """
        return self.current_thresholds.risk_multiplier
    
    def override_environment(self,
                             road_condition: RoadCondition = None,
                             weather_condition: WeatherCondition = None,
                             temperature: float = None,
                             road_temperature: float = None,
                             is_night: bool = None,
                             visibility: float = None):
        """
        手动覆盖环境参数（用于测试）
        """
        if road_condition is not None:
            self.environment.road_condition = road_condition
        if weather_condition is not None:
            self.environment.weather_condition = weather_condition
        if temperature is not None:
            self.environment.temperature = temperature
        if road_temperature is not None:
            self.environment.road_temperature = road_temperature
        if is_night is not None:
            self.environment.is_night = is_night
        if visibility is not None:
            self.environment.visibility = visibility
            
        # 重新计算阈值
        risk_score = self.environment.risk_score()
        multiplier = max(0.5, 1.0 - (risk_score - 1.0) * 0.5)
        self._calculate_thresholds(multiplier)
        self._notify_callbacks()
        
    def get_status_report(self) -> str:
        """
        获取状态报告（中文）
        """
        risk_level = self.get_risk_level()
        env = self.environment
        
        road_desc = {
            RoadCondition.DRY: '干燥',
            RoadCondition.WET: '湿滑',
            RoadCondition.SLUSH: '融雪',
            RoadCondition.SNOW: '积雪',
            RoadCondition.ICE: '结冰',
            RoadCondition.FROZEN_RAIN: '冻雨'
        }
        
        weather_desc = {
            WeatherCondition.CLEAR: '晴朗',
            WeatherCondition.CLOUDY: '多云',
            WeatherCondition.RAIN: '下雨',
            WeatherCondition.SNOW: '下雪',
            WeatherCondition.SLEET: '冻雨',
            WeatherCondition.FOG: '大雾'
        }
        
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║          长春冬季特供 - 冻雨/冰雪路面风险自适应系统            ║
╠══════════════════════════════════════════════════════════════╣
║  当前环境状况:                                                 ║
║    天气: {weather_desc.get(env.weather_condition, '未知'):>42}  ║
║    路面: {road_desc.get(env.road_condition, '未知'):>42}  ║
║    气温: {env.temperature:.1f}°C{' (夜间)' if env.is_night else '':>31}  ║
║    路温: {env.road_temperature:.1f}°C{' (可能结冰)' if env.road_temperature < 4 else '':>30}  ║
║    能见度: {env.visibility:.1f}公里{'>':>34}  ║
╠══════════════════════════════════════════════════════════════╣
║  当前风险等级:                                                 ║
║    等级: {risk_level['name']:>45}  ║
║    风险评分: {risk_level['risk_score']:.2f}/2.0{'>':>34}  ║
║    阈值乘数: {self.get_threshold_change_percentage():.0%} (原始阈值 × {self.get_threshold_change_percentage():.2f})      ║
╠══════════════════════════════════════════════════════════════╣
║  自适应阈值调整:                                                ║
║    眼睛闭合阈值: {self.base_thresholds.eye_ar_threshold:.2f} → {self.current_thresholds.eye_ar_threshold:.2f}            ║
║    PERCLOS阈值: {self.base_thresholds.perclos_threshold:.2f} → {self.current_thresholds.perclos_threshold:.2f}              ║
║    打哈欠阈值: {self.base_thresholds.yawn_threshold:.2f} → {self.current_thresholds.yawn_threshold:.2f}              ║
║    报警延迟: {self.base_thresholds.alarm_level1_duration:.0f}s → {self.current_thresholds.alarm_level1_duration:.0f}s (一级)  ║
╠══════════════════════════════════════════════════════════════╣
║  提示: {get_risk_tip(risk_level['index'], env):<50}  ║
╚══════════════════════════════════════════════════════════════╝
"""
        return report


def get_risk_tip(risk_level: int, env: EnvironmentInfo) -> str:
    """
    获取风险提示（长春本地化）
    """
    tips = {
        0: [
            "路面状况良好，请保持安全驾驶",
            "天气晴朗，注意防晒",
            "正常行驶，保持车距"
        ],
        1: [
            "路面轻微湿滑，请小心驾驶",
            "建议适当增加车距",
            "注意路面可能有积水"
        ],
        2: [
            "路面状况较差，建议减速行驶",
            "避免急刹车和猛打方向",
            "建议打开雾灯或近光灯"
        ],
        3: [
            "极端危险！请立即寻找安全地点停车",
            "冻雨/结冰路面，极易发生侧滑",
            "保持双倍安全车距，避免任何急操作"
        ]
    }
    
    base_tips = tips.get(risk_level, tips[0])
    
    # 添加长春特色提示
    if env.road_condition == RoadCondition.FROZEN_RAIN:
        return "冻雨天气！长春路面极易结冰，务必极其小心！"
    elif env.road_condition == RoadCondition.ICE:
        return "路面结冰！长春老司机都知道，尽量别出门！"
    elif env.road_condition == RoadCondition.SNOW:
        return "积雪路面，请使用雪地胎或防滑链"
    elif env.road_temperature < 4 and env.road_temperature > -2:
        return "接近0度，小心黑冰！长春这种天气最坑人"
    elif env.is_night and env.is_rain_or_snow:
        return "夜间雨雪天气，能见度极低，请减速"
        
    return base_tips[risk_level] if risk_level < len(base_tips) else base_tips[0]


class RoadConditionVisualizer:
    """
    路面状况可视化器
    在视频帧上显示环境信息和风险提示
    """
    
    def __init__(self, risk_manager: AdaptiveRiskManager):
        """
        初始化可视化器
        
        参数:
            risk_manager: 自适应风险管理实例
        """
        self.risk_manager = risk_manager
        
    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        在视频帧上绘制环境信息
        
        参数:
            frame: 输入帧（BGR格式）
            
        返回:
            绘制后的帧
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 获取当前状态
        env = self.risk_manager.get_environment()
        risk_level = self.risk_manager.get_risk_level()
        thresholds = self.risk_manager.get_thresholds()
        base_thresholds = self.risk_manager.base_thresholds
        
        # 绘制区域
        start_x = w - 220
        start_y = 15
        line_height = 20
        padding = 5
        
        # 标题
        cv2.putText(display_frame, "【长春特供】",
                   (start_x, start_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        start_y += line_height
        
        cv2.putText(display_frame, "环境风险自适应",
                   (start_x, start_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        start_y += line_height + 5
        
        # 分隔线
        cv2.line(display_frame, (start_x, start_y), (w - 10, start_y), 
                (100, 100, 100), 1)
        start_y += 8
        
        # 天气和路面
        weather_desc = self._get_weather_short(env.weather_condition)
        road_desc = self._get_road_short(env.road_condition)
        
        cv2.putText(display_frame, f"天气: {weather_desc}",
                   (start_x, start_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        start_y += line_height - 2
        
        cv2.putText(display_frame, f"路面: {road_desc}",
                   (start_x, start_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        start_y += line_height - 2
        
        # 温度
        temp_color = (255, 100, 100) if env.road_temperature < 4 else (200, 200, 200)
        cv2.putText(display_frame, f"气温: {env.temperature:.0f}°C 路温: {env.road_temperature:.0f}°C",
                   (start_x, start_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, temp_color, 1)
        start_y += line_height + 3
        
        # 分隔线
        cv2.line(display_frame, (start_x, start_y), (w - 10, start_y), 
                (100, 100, 100), 1)
        start_y += 8
        
        # 风险等级
        risk_color = risk_level['color']
        cv2.putText(display_frame, f"风险: {risk_level['name']}",
                   (start_x, start_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, risk_color, 2)
        start_y += line_height
        
        # 风险评分条
        bar_width = 150
        score = risk_level['risk_score'] / 2.0  # 归一化到0-1
        filled_width = int(score * bar_width)
        
        # 背景条
        cv2.rectangle(display_frame,
                     (start_x, start_y), (start_x + bar_width, start_y + 12),
                     (50, 50, 50), -1)
                     
        # 填充条
        cv2.rectangle(display_frame,
                     (start_x, start_y), (start_x + filled_width, start_y + 12),
                     risk_color, -1)
                     
        # 边框
        cv2.rectangle(display_frame,
                     (start_x, start_y), (start_x + bar_width, start_y + 12),
                     (255, 255, 255), 1)
                     
        # 风险评分文字
        cv2.putText(display_frame, f"{risk_level['risk_score']:.2f}/2.0",
                   (start_x + bar_width + 5, start_y + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        start_y += 20
        
        # 阈值调整百分比
        multiplier = self.risk_manager.get_threshold_change_percentage()
        if multiplier < 1.0:
            cv2.putText(display_frame, f"阈值已降低: {(1-multiplier):.0%}",
                       (start_x, start_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        else:
            cv2.putText(display_frame, "阈值: 正常",
                       (start_x, start_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        start_y += line_height + 3
        
        # 分隔线
        cv2.line(display_frame, (start_x, start_y), (w - 10, start_y), 
                (100, 100, 100), 1)
        start_y += 8
        
        # 提示
        tip = get_risk_tip(risk_level['index'], env)
        # 换行显示长提示
        if len(tip) > 18:
            # 分成两行
            split_idx = len(tip) // 2
            line1 = tip[:split_idx]
            line2 = tip[split_idx:]
            
            cv2.putText(display_frame, line1,
                       (start_x, start_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, risk_color, 1)
            start_y += line_height - 2
            cv2.putText(display_frame, line2,
                       (start_x, start_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, risk_color, 1)
        else:
            cv2.putText(display_frame, tip,
                       (start_x, start_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, risk_color, 1)
            
        # 如果是特殊危险状况，添加闪烁效果
        if risk_level['index'] >= 2:
            # 在左上角添加警示闪烁条
            current_time = time.time()
            if int(current_time * 2) % 2 == 0:
                cv2.rectangle(display_frame, (0, 0), (w, 8), risk_color, -1)
                
        return display_frame
    
    def _get_weather_short(self, weather: WeatherCondition) -> str:
        """
        获取天气简短描述
        """
        descs = {
            WeatherCondition.CLEAR: '晴',
            WeatherCondition.CLOUDY: '多云',
            WeatherCondition.RAIN: '下雨',
            WeatherCondition.SNOW: '下雪',
            WeatherCondition.SLEET: '冻雨',
            WeatherCondition.FOG: '大雾'
        }
        return descs.get(weather, '未知')
    
    def _get_road_short(self, road: RoadCondition) -> str:
        """
        获取路面简短描述
        """
        descs = {
            RoadCondition.DRY: '干燥',
            RoadCondition.WET: '湿滑',
            RoadCondition.SLUSH: '融雪',
            RoadCondition.SNOW: '积雪',
            RoadCondition.ICE: '结冰',
            RoadCondition.FROZEN_RAIN: '冻雨'
        }
        return descs.get(road, '未知')
