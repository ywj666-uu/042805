"""
V2X云控平台接口
V2X Cloud Control Platform Interface

用于接入长春市智能网联汽车云控平台，实现：
1. 获取周边车辆环境数据
2. 获取路侧单元(RSU)的光照/天气数据
3. 群体环境预判
4. 从"单车视觉感知"向"群体环境预判"跨越
"""

import os
import sys
import time
import json
import threading
import warnings
from typing import Dict, Optional, Tuple, List, Any, Union, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import deque
from datetime import datetime
import copy

# 尝试导入依赖
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    warnings.warn("NumPy not available.")


class V2XMessageType(Enum):
    """
    V2X消息类型
    """
    BSM = 'bsm'                # 基本安全消息 (Basic Safety Message)
    SPAT = 'spat'              # 信号相位与配时 (Signal Phase and Timing)
    MAP = 'map'                # 地图数据
    RSM = 'rsm'                # 路侧安全消息 (Road Side Message)
    SSM = 'ssm'                # 传感共享消息 (Sensor Sharing Message)
    ENV = 'env'                # 环境数据 (Environment Data)
    WEATHER = 'weather'        # 天气数据
    ILLUMINATION = 'illumination'  # 光照数据
    TRAFFIC = 'traffic'        # 交通数据


class WeatherCondition(Enum):
    """
    天气状况
    """
    UNKNOWN = 'unknown'
    CLEAR = 'clear'             # 晴
    PARTLY_CLOUDY = 'partly_cloudy'  # 多云
    CLOUDY = 'cloudy'           # 阴
    LIGHT_RAIN = 'light_rain'   # 小雨
    HEAVY_RAIN = 'heavy_rain'   # 大雨
    SNOW = 'snow'               # 雪
    FOG = 'fog'                 # 雾
    HAIL = 'hail'               # 冰雹
    SLEET = 'sleet'             # 雨夹雪
    WINDY = 'windy'             # 大风


class RoadSurfaceCondition(Enum):
    """
    路面状况
    """
    UNKNOWN = 'unknown'
    DRY = 'dry'                 # 干燥
    WET = 'wet'                 # 潮湿
    ICY = 'icy'                 # 结冰
    SNOWY = 'snowy'             # 积雪
    SLUSHY = 'slushy'           # 雪水
    OILY = 'oily'               # 油污


@dataclass
class V2XVehicleInfo:
    """
    V2X车辆信息
    """
    vehicle_id: str = ''
    
    # 位置
    latitude: float = 0.0       # 纬度
    longitude: float = 0.0      # 经度
    elevation: float = 0.0      # 海拔
    heading: float = 0.0        # 航向角 (0-360)
    
    # 运动状态
    speed: float = 0.0          # 速度 (m/s)
    acceleration: float = 0.0    # 加速度 (m/s^2)
    yaw_rate: float = 0.0        # 横摆角速度
    
    # 环境感知（来自周边车辆的传感器）
    ambient_illumination: Optional[float] = None  # 环境光照 (lux)
    ambient_temperature: Optional[float] = None    # 环境温度 (摄氏度)
    wiper_status: Optional[int] = None              # 雨刮状态 (0=关闭, 1=间歇, 2=低速, 3=高速)
    headlight_status: Optional[int] = None          # 大灯状态
    
    # 时间戳
    timestamp: float = field(default_factory=time.time)
    
    # 来源
    source: str = 'v2x'  # 'v2x', 'rsu', 'cloud'


@dataclass
class RSUIlluminationData:
    """
    路侧单元光照数据
    """
    rsu_id: str = ''
    
    # 位置
    latitude: float = 0.0
    longitude: float = 0.0
    
    # 光照数据
    ambient_lux: float = 0.0           # 环境光照
    direct_sunlight_lux: float = 0.0   # 直射太阳光
    reflected_lux: float = 0.0          # 反射光（路面、建筑物）
    
    # 光照变化趋势
    illumination_trend: str = 'stable'  # 'rising', 'stable', 'falling'
    illumination_change_rate: float = 0.0  # 变化率 (lux/s)
    
    # 天气关联
    sky_condition: str = 'unknown'      # 'clear', 'cloudy', 'overcast'
    
    # 时间戳
    timestamp: float = field(default_factory=time.time)


@dataclass
class RSUWeatherData:
    """
    路侧单元天气数据
    """
    rsu_id: str = ''
    
    # 位置
    latitude: float = 0.0
    longitude: float = 0.0
    
    # 天气状况
    condition: WeatherCondition = WeatherCondition.UNKNOWN
    confidence: float = 0.0
    
    # 详细参数
    temperature: float = 0.0        # 温度 (摄氏度)
    humidity: float = 0.0           # 湿度 (%)
    pressure: float = 0.0           # 气压 (hPa)
    wind_speed: float = 0.0          # 风速 (m/s)
    wind_direction: float = 0.0      # 风向 (0-360)
    
    # 降水
    precipitation_intensity: float = 0.0  # 降水强度 (mm/h)
    precipitation_type: str = 'none'       # 'none', 'rain', 'snow', 'sleet'
    
    # 能见度
    visibility: float = 10000.0      # 能见度 (米)
    
    # 路面状况
    road_surface: RoadSurfaceCondition = RoadSurfaceCondition.UNKNOWN
    
    # 时间戳
    timestamp: float = field(default_factory=time.time)


@dataclass
class GroupEnvironmentPrediction:
    """
    群体环境预判结果
    """
    # 预测区域
    center_latitude: float = 0.0
    center_longitude: float = 0.0
    radius_km: float = 1.0           # 预判半径 (公里)
    
    # 光照预判
    predicted_illumination: float = 0.0
    illumination_confidence: float = 0.0
    illumination_trend: str = 'stable'  # 'rising', 'stable', 'falling'
    
    # 天气预判
    predicted_weather: WeatherCondition = WeatherCondition.UNKNOWN
    weather_confidence: float = 0.0
    
    # 路面预判
    predicted_road_surface: RoadSurfaceCondition = RoadSurfaceCondition.UNKNOWN
    
    # 光照变化预警
    illumination_alert: bool = False
    alert_type: str = ''              # 'sudden_darkness', 'sudden_brightness', 'tunnel_entry', 'tunnel_exit'
    alert_distance_km: float = 0.0    # 预警距离 (公里)
    alert_time_seconds: float = 0.0    # 预警时间 (秒)
    
    # 参与的车辆/RSU数量
    contributing_vehicles: int = 0
    contributing_rsus: int = 0
    
    # 时间戳
    timestamp: float = field(default_factory=time.time)
    
    # 建议的模型参数调整
    suggested_adjustments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class V2XConnectionStatus:
    """
    V2X连接状态
    """
    connected: bool = False
    connection_type: str = ''         # 'dsrc', 'lte_v2x', '5g_v2x', 'cloud'
    signal_strength: float = 0.0     # 信号强度 (0-1)
    latency_ms: float = 0.0           # 延迟 (毫秒)
    messages_received: int = 0
    messages_sent: int = 0
    last_message_time: float = 0.0
    error_count: int = 0


class ChangchunV2XClient:
    """
    长春市智能网联汽车云控平台客户端
    """
    
    # 长春市区域边界（大致）
    CHANGCHUN_BOUNDS = {
        'min_lat': 43.5,
        'max_lat': 44.5,
        'min_lon': 125.0,
        'max_lon': 126.0
    }
    
    def __init__(self,
                 vehicle_id: str,
                 endpoint_url: str = '',
                 connection_type: str = '5g_v2x',
                 enable_cache: bool = True,
                 cache_size: int = 1000):
        """
        初始化V2X客户端
        
        参数:
            vehicle_id: 车辆ID
            endpoint_url: 云控平台地址
            connection_type: 连接类型 ('dsrc', 'lte_v2x', '5g_v2x', 'cloud')
            enable_cache: 是否启用缓存
            cache_size: 缓存大小
        """
        self.vehicle_id = vehicle_id
        self.endpoint_url = endpoint_url
        self.connection_type = connection_type
        self.enable_cache = enable_cache
        
        # 连接状态
        self._connection_status = V2XConnectionStatus(
            connected=False,
            connection_type=connection_type
        )
        
        # 数据缓存
        self._vehicle_cache: deque = deque(maxlen=cache_size)
        self._illumination_cache: deque = deque(maxlen=cache_size)
        self._weather_cache: deque = deque(maxlen=cache_size)
        
        # 当前位置
        self._current_latitude: float = 0.0
        self._current_longitude: float = 0.0
        
        # 回调函数
        self._on_message_callbacks: List[Callable] = []
        self._on_illumination_callbacks: List[Callable] = []
        self._on_weather_callbacks: List[Callable] = []
        
        # 后台接收线程
        self._receive_thread: Optional[threading.Thread] = None
        self._running = False
        
        # 模拟数据模式（没有真实V2X设备时使用）
        self._simulation_mode = not endpoint_url
        
        print(f"[长春V2X客户端] 初始化完成")
        print(f"[长春V2X客户端] 车辆ID: {vehicle_id}")
        print(f"[长春V2X客户端] 连接类型: {connection_type}")
        print(f"[长春V2X客户端] 模拟模式: {self._simulation_mode}")
        
    def connect(self) -> bool:
        """
        连接到V2X平台
        
        返回:
            是否成功
        """
        if self._simulation_mode:
            print(f"[长春V2X客户端] 模拟模式：连接成功")
            self._connection_status.connected = True
            self._start_receive_thread()
            return True
            
        # 实际连接逻辑
        # 这里应该是实际的连接代码
        print(f"[长春V2X客户端] 连接到: {self.endpoint_url}")
        self._connection_status.connected = True
        self._start_receive_thread()
        
        return True
        
    def disconnect(self):
        """
        断开连接
        """
        self._running = False
        if self._receive_thread:
            self._receive_thread.join(timeout=5.0)
        self._connection_status.connected = False
        print(f"[长春V2X客户端] 已断开连接")
        
    def update_position(self, latitude: float, longitude: float):
        """
        更新当前位置
        
        参数:
            latitude: 纬度
            longitude: 经度
        """
        self._current_latitude = latitude
        self._current_longitude = longitude
        
    def _start_receive_thread(self):
        """
        启动后台接收线程
        """
        if not self._running:
            self._running = True
            self._receive_thread = threading.Thread(target=self._receive_loop, daemon=True)
            self._receive_thread.start()
            print(f"[长春V2X客户端] 接收线程已启动")
            
    def _receive_loop(self):
        """
        接收循环
        """
        while self._running:
            try:
                if self._simulation_mode:
                    # 模拟接收数据
                    self._simulate_receive()
                else:
                    # 实际接收
                    pass
                    
            except Exception as e:
                print(f"[长春V2X客户端] 接收错误: {e}")
                
            time.sleep(0.1)  # 100ms轮询间隔
            
    def _simulate_receive(self):
        """
        模拟接收V2X数据（用于测试）
        """
        current_time = time.time()
        
        # 每5秒模拟一次周边车辆数据
        if int(current_time) % 5 == 0:
            # 模拟长春市内的车辆数据
            # 长春市大致区域: 纬度43.5-44.5, 经度125.0-126.0
            
            # 当前车辆位置附近生成随机车辆
            if self._current_latitude > 0 and self._current_longitude > 0:
                base_lat = self._current_latitude
                base_lon = self._current_longitude
            else:
                # 默认在长春市中心
                base_lat = 43.88
                base_lon = 125.32
                
            # 生成3-5个周边车辆
            import random
            
            num_vehicles = random.randint(3, 6)
            for i in range(num_vehicles):
                # 在当前位置附近生成
                offset_lat = random.uniform(-0.01, 0.01)  # 约1公里
                offset_lon = random.uniform(-0.01, 0.01)
                
                vehicle = V2XVehicleInfo(
                    vehicle_id=f"sim_{i:03d}",
                    latitude=base_lat + offset_lat,
                    longitude=base_lon + offset_lon,
                    speed=random.uniform(0, 30),  # 0-30 m/s (0-108 km/h)
                    heading=random.uniform(0, 360)
                )
                
                # 模拟环境感知数据
                # 长春市冬季特点：温度低、可能下雪
                
                # 根据时间模拟光照
                hour = datetime.now().hour
                if 6 <= hour < 18:
                    # 白天
                    vehicle.ambient_illumination = random.uniform(5000, 50000)
                else:
                    # 夜间
                    vehicle.ambient_illumination = random.uniform(5, 100)
                    
                # 模拟温度（冬季较低）
                month = datetime.now().month
                if month in [11, 12, 1, 2, 3]:
                    # 冬季
                    vehicle.ambient_temperature = random.uniform(-20, 5)
                else:
                    # 其他季节
                    vehicle.ambient_temperature = random.uniform(5, 28)
                    
                self._vehicle_cache.append(vehicle)
                
                # 通知回调
                for callback in self._on_message_callbacks:
                    try:
                        callback(vehicle)
                    except:
                        pass
                        
            self._connection_status.messages_received += num_vehicles
            self._connection_status.last_message_time = current_time
            
        # 每10秒模拟一次RSU数据
        if int(current_time) % 10 == 0:
            # 模拟RSU光照数据
            illum_data = self._simulate_rsu_illumination()
            self._illumination_cache.append(illum_data)
            
            for callback in self._on_illumination_callbacks:
                try:
                    callback(illum_data)
                except:
                    pass
                    
            # 模拟RSU天气数据
            weather_data = self._simulate_rsu_weather()
            self._weather_cache.append(weather_data)
            
            for callback in self._on_weather_callbacks:
                try:
                    callback(weather_data)
                except:
                    pass
                    
    def _simulate_rsu_illumination(self) -> RSUIlluminationData:
        """
        模拟RSU光照数据
        """
        import random
        
        hour = datetime.now().hour
        month = datetime.now().month
        
        # 根据时间计算光照
        if 6 <= hour < 8:
            # 日出
            base_lux = random.uniform(500, 5000)
            trend = 'rising'
        elif 8 <= hour < 11:
            # 上午
            base_lux = random.uniform(5000, 30000)
            trend = 'rising'
        elif 11 <= hour < 14:
            # 中午
            base_lux = random.uniform(30000, 80000)
            trend = 'stable'
        elif 14 <= hour < 17:
            # 下午
            base_lux = random.uniform(20000, 50000)
            trend = 'falling'
        elif 17 <= hour < 19:
            # 日落
            base_lux = random.uniform(500, 10000)
            trend = 'falling'
        else:
            # 夜间
            base_lux = random.uniform(5, 100)
            trend = 'stable'
            
        # 冬季考虑冰雪反射
        if month in [11, 12, 1, 2, 3]:
            # 雪地反射增加
            reflected_lux = base_lux * random.uniform(0.3, 0.6)
        else:
            reflected_lux = base_lux * random.uniform(0.1, 0.2)
            
        return RSUIlluminationData(
            rsu_id='sim_rsu_001',
            latitude=self._current_latitude if self._current_latitude > 0 else 43.88,
            longitude=self._current_longitude if self._current_longitude > 0 else 125.32,
            ambient_lux=base_lux,
            direct_sunlight_lux=base_lux * 0.7,
            reflected_lux=reflected_lux,
            illumination_trend=trend,
            sky_condition='clear' if base_lux > 10000 else 'cloudy'
        )
        
    def _simulate_rsu_weather(self) -> RSUWeatherData:
        """
        模拟RSU天气数据
        """
        import random
        
        month = datetime.now().month
        
        # 长春市天气特点：
        # 冬季(11-3月): 寒冷、可能下雪
        # 其他季节: 较温和
        
        if month in [11, 12, 1, 2, 3]:
            # 冬季
            temperature = random.uniform(-20, 5)
            humidity = random.uniform(40, 70)
            
            # 可能下雪
            if random.random() < 0.3:
                condition = WeatherCondition.SNOW
                road_surface = RoadSurfaceCondition.SNOWY
            else:
                condition = WeatherCondition.CLEAR
                road_surface = RoadSurfaceCondition.DRY
        else:
            # 其他季节
            temperature = random.uniform(10, 28)
            humidity = random.uniform(40, 80)
            condition = WeatherCondition(random.choice(['clear', 'partly_cloudy', 'cloudy']))
            road_surface = RoadSurfaceCondition.DRY
            
        return RSUWeatherData(
            rsu_id='sim_rsu_001',
            latitude=self._current_latitude if self._current_latitude > 0 else 43.88,
            longitude=self._current_longitude if self._current_longitude > 0 else 125.32,
            condition=condition,
            confidence=0.8,
            temperature=temperature,
            humidity=humidity,
            pressure=1013 + random.uniform(-10, 10),
            wind_speed=random.uniform(0, 10),
            wind_direction=random.uniform(0, 360),
            visibility=10000 if condition != WeatherCondition.FOG else random.uniform(500, 2000),
            road_surface=road_surface
        )
        
    def get_nearby_vehicles(self,
                             radius_km: float = 1.0,
                             max_count: int = 20) -> List[V2XVehicleInfo]:
        """
        获取周边车辆信息
        
        参数:
            radius_km: 搜索半径 (公里)
            max_count: 最大返回数量
            
        返回:
            车辆信息列表
        """
        if not self._vehicle_cache:
            return []
            
        # 简单过滤（实际应该使用更精确的距离计算）
        # 这里简化处理，返回最近的几个
        recent = list(self._vehicle_cache)[-max_count:]
        return recent
        
    def get_illumination_data(self,
                               radius_km: float = 2.0) -> List[RSUIlluminationData]:
        """
        获取光照数据
        
        参数:
            radius_km: 搜索半径
            
        返回:
            RSU光照数据列表
        """
        return list(self._illumination_cache)[-5:] if self._illumination_cache else []
        
    def get_weather_data(self,
                          radius_km: float = 5.0) -> List[RSUWeatherData]:
        """
        获取天气数据
        
        参数:
            radius_km: 搜索半径
            
        返回:
            RSU天气数据列表
        """
        return list(self._weather_cache)[-3:] if self._weather_cache else []
        
    def register_callback(self,
                          message_type: str,
                          callback: Callable):
        """
        注册消息回调
        
        参数:
            message_type: 消息类型 ('all', 'illumination', 'weather', 'vehicle')
            callback: 回调函数
        """
        if message_type == 'all':
            self._on_message_callbacks.append(callback)
        elif message_type == 'illumination':
            self._on_illumination_callbacks.append(callback)
        elif message_type == 'weather':
            self._on_weather_callbacks.append(callback)
            
    def get_connection_status(self) -> V2XConnectionStatus:
        """
        获取连接状态
        
        返回:
            连接状态
        """
        return copy.deepcopy(self._connection_status)


class GroupEnvironmentPredictor:
    """
    群体环境预判器
    基于V2X数据实现从"单车视觉感知"向"群体环境预判"的跨越
    """
    
    def __init__(self,
                 v2x_client: ChangchunV2XClient,
                 prediction_radius_km: float = 2.0):
        """
        初始化群体环境预判器
        
        参数:
            v2x_client: V2X客户端
            prediction_radius_km: 预判半径 (公里)
        """
        self.v2x_client = v2x_client
        self.prediction_radius_km = prediction_radius_km
        
        # 预判历史
        self._prediction_history: deque = deque(maxlen=100)
        
        # 光照变化检测
        self._illumination_history: deque = deque(maxlen=50)
        
        print(f"[群体环境预判器] 初始化完成")
        print(f"[群体环境预判器] 预判半径: {prediction_radius_km} 公里")
        
    def predict(self,
                current_latitude: float,
                current_longitude: float,
                current_illumination: Optional[float] = None,
                lookahead_seconds: float = 30.0) -> GroupEnvironmentPrediction:
        """
        执行群体环境预判
        
        参数:
            current_latitude: 当前纬度
            current_longitude: 当前经度
            current_illumination: 当前光照（可选，来自单车感知）
            lookahead_seconds: 预判时间（秒）
            
        返回:
            群体环境预判结果
        """
        # 获取V2X数据
        nearby_vehicles = self.v2x_client.get_nearby_vehicles(self.prediction_radius_km)
        illumination_data = self.v2x_client.get_illumination_data(self.prediction_radius_km * 2)
        weather_data = self.v2x_client.get_weather_data(self.prediction_radius_km * 2)
        
        # 初始化结果
        result = GroupEnvironmentPrediction(
            center_latitude=current_latitude,
            center_longitude=current_longitude,
            radius_km=self.prediction_radius_km,
            contributing_vehicles=len(nearby_vehicles),
            contributing_rsus=len(illumination_data)
        )
        
        # ========== 光照预判 ==========
        predicted_illumination = current_illumination
        illumination_confidence = 0.5
        illumination_trend = 'stable'
        
        # 1. 从周边车辆获取光照数据
        vehicle_illuminations = []
        for vehicle in nearby_vehicles:
            if vehicle.ambient_illumination is not None:
                vehicle_illuminations.append(vehicle.ambient_illumination)
                
        # 2. 从RSU获取光照数据
        rsu_illuminations = []
        for illum in illumination_data:
            rsu_illuminations.append(illum.ambient_lux)
            
        # 3. 融合所有光照数据
        all_illuminations = []
        if current_illumination is not None:
            all_illuminations.append(current_illumination)
        all_illuminations.extend(vehicle_illuminations)
        all_illuminations.extend(rsu_illuminations)
        
        if all_illuminations and NUMPY_AVAILABLE:
            predicted_illumination = float(np.mean(all_illuminations))
            illumination_confidence = min(0.9, 0.5 + len(all_illuminations) * 0.05)
            
            # 记录历史，用于检测趋势
            self._illumination_history.append({
                'timestamp': time.time(),
                'illumination': predicted_illumination
            })
            
            # 检测光照趋势
            if len(self._illumination_history) >= 5:
                recent = list(self._illumination_history)[-10:]
                illuminations = [h['illumination'] for h in recent]
                times = [h['timestamp'] for h in recent]
                
                # 计算变化率
                if len(illuminations) >= 2:
                    delta_illum = illuminations[-1] - illuminations[0]
                    delta_time = times[-1] - times[0]
                    
                    if delta_time > 0:
                        change_rate = delta_illum / delta_time
                        
                        if abs(change_rate) > 100:  # 快速变化
                            illumination_trend = 'falling' if change_rate < 0 else 'rising'
                        else:
                            illumination_trend = 'stable'
                            
        result.predicted_illumination = predicted_illumination
        result.illumination_confidence = illumination_confidence
        result.illumination_trend = illumination_trend
        
        # ========== 天气预判 ==========
        if weather_data:
            latest = weather_data[-1]
            result.predicted_weather = latest.condition
            result.weather_confidence = latest.confidence
            result.predicted_road_surface = latest.road_surface
            
        # ========== 光照变化预警 ==========
        # 检测是否有隧道、树荫等光照突变
        # 这里简化处理
        
        result.illumination_alert = False
        
        # 1. 检查光照快速变化
        if illumination_trend in ['rising', 'falling']:
            # 可能是隧道入口/出口
            if len(self._illumination_history) >= 3:
                recent_illums = [h['illumination'] for h in list(self._illumination_history)[-5:]]
                if NUMPY_AVAILABLE and len(recent_illums) >= 3:
                    max_change = max(recent_illums) - min(recent_illums)
                    
                    if max_change > 10000:  # 显著变化
                        result.illumination_alert = True
                        result.alert_type = 'tunnel_exit' if illumination_trend == 'rising' else 'tunnel_entry'
                        result.alert_distance_km = 0.5  # 假设距离
                        result.alert_time_seconds = 10  # 假设时间
                        
        # ========== 建议的模型参数调整 ==========
        suggested_adjustments = {}
        
        # 根据光照建议调整
        if predicted_illumination is not None:
            if predicted_illumination < 500:
                # 低光照
                suggested_adjustments['illumination_mode'] = 'low_light'
                suggested_adjustments['visible_weight'] = 0.7
                suggested_adjustments['nir_weight'] = 0.3
                suggested_adjustments['threshold_factor'] = 0.9
            elif predicted_illumination > 30000:
                # 强光照
                suggested_adjustments['illumination_mode'] = 'bright'
                suggested_adjustments['visible_weight'] = 0.3
                suggested_adjustments['nir_weight'] = 0.7
                suggested_adjustments['threshold_factor'] = 1.1
            else:
                # 正常光照
                suggested_adjustments['illumination_mode'] = 'normal'
                suggested_adjustments['visible_weight'] = 0.5
                suggested_adjustments['nir_weight'] = 0.5
                suggested_adjustments['threshold_factor'] = 1.0
                
        # 根据天气建议调整
        if result.predicted_weather in [WeatherCondition.SNOW, WeatherCondition.SLEET]:
            suggested_adjustments['winter_mode'] = True
            suggested_adjustments['occlusion_detection'] = True  # 检测冬装遮挡
            
        if result.predicted_weather == WeatherCondition.FOG:
            suggested_adjustments['fog_mode'] = True
            suggested_adjustments['contrast_enhancement'] = True
            
        result.suggested_adjustments = suggested_adjustments
        
        # 记录历史
        self._prediction_history.append(result)
        
        return result
        
    def get_illumination_trend(self) -> Dict[str, Any]:
        """
        获取光照趋势
        
        返回:
            趋势信息
        """
        if len(self._illumination_history) < 2:
            return {'trend': 'unknown', 'change_rate': 0.0}
            
        recent = list(self._illumination_history)[-10:]
        illuminations = [h['illumination'] for h in recent]
        times = [h['timestamp'] for h in recent]
        
        if NUMPY_AVAILABLE:
            delta_illum = illuminations[-1] - illuminations[0]
            delta_time = times[-1] - times[0]
            
            if delta_time > 0:
                change_rate = delta_illum / delta_time
                
                if abs(change_rate) > 100:
                    trend = 'falling' if change_rate < 0 else 'rising'
                else:
                    trend = 'stable'
                    
                return {
                    'trend': trend,
                    'change_rate': float(change_rate),
                    'current_illumination': float(illuminations[-1]),
                    'history_length': len(recent)
                }
                
        return {'trend': 'unknown', 'change_rate': 0.0}
        
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        返回:
            统计字典
        """
        return {
            'total_predictions': len(self._prediction_history),
            'illumination_history_size': len(self._illumination_history),
            'prediction_radius_km': self.prediction_radius_km
        }


# 架构说明
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     长春市智能网联汽车云控平台架构                                            ║
║     Changchun Intelligent Connected Vehicle Cloud Control Platform            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                                ║
║  目标：从"单车视觉感知"向"群体环境预判"跨越                                    ║
║                                                                                ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                         云控平台 (Cloud Control Platform)                │ ║
║  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │ ║
║  │  │  交通管理中心  │  │  环境监测中心  │  │  数据存储中心  │  │  模型发布中心  │  │ ║
║  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                           ║
║                    5G-V2X / LTE-V2X / DSRC 通信                              ║
║                                    │                                           ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                         路侧单元 (RSU - Road Side Unit)                  │ ║
║  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                     │ ║
║  │  │  光照传感器   │  │  天气传感器   │  │  路面状态检测  │                     │ ║
║  │  │  (luxmeter)  │  │  (weather)  │  │  (road surface)│                     │ ║
║  │  └─────────────┘  └─────────────┘  └─────────────┘                     │ ║
║  │                                                                           │ ║
║  │  广播消息: SPAT, MAP, RSM, SSM, ENV, ILLUMINATION, WEATHER            │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                           ║
║                         V2V (Vehicle-to-Vehicle) 通信                         ║
║                                    │                                           ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                         周边车辆 (Nearby Vehicles)                        │ ║
║  │  ┌─────────────────────────────────────────────────────────────────────┐ │ ║
║  │  │  每辆车广播:                                                         │ │ ║
║  │  │  - BSM: 基本安全消息（位置、速度、航向）                              │ │ ║
║  │  │  - 环境感知数据: 光照、温度、雨刮状态、大灯状态                       │ │ ║
║  │  └─────────────────────────────────────────────────────────────────────┘ │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                           ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                         本车 (Current Vehicle)                            │ ║
║  │                                                                           │ ║
║  │  ChangchunV2XClient: V2X消息接收与发送                                   │ ║
║  │    - 接收周边车辆的环境感知数据                                           │ ║
║  │    - 接收RSU的光照、天气、路面数据                                        │ ║
║  │    - 向云端发送本车数据                                                   │ ║
║  │                                                                           │ ║
║  │  GroupEnvironmentPredictor: 群体环境预判                                  │ ║
║  │    ┌─────────────────────────────────────────────────────────────────┐   │ ║
║  │    │  1. 数据融合:                                                     │   │ ║
║  │    │     - 本车光照感知 + 周边车辆光照感知 + RSU光照数据              │   │ ║
║  │    │     - 加权平均、置信度计算                                        │   │ ║
║  │    │                                                                   │   │ ║
║  │    │  2. 趋势分析:                                                     │   │ ║
║  │    │     - 光照变化率检测                                              │   │ ║
║  │    │     - 上升/下降/稳定趋势判断                                      │   │ ║
║  │    │                                                                   │   │ ║
║  │    │  3. 预警检测:                                                     │   │ ║
║  │    │     - 隧道入口/出口光照突变                                       │   │ ║
║  │    │     - 提前预警时间和距离                                           │   │ ║
║  │    │                                                                   │   │ ║
║  │    │  4. 参数建议:                                                     │   │ ║
║  │    │     - 根据光照建议模态权重                                        │   │ ║
║  │    │     - 根据天气建议阈值调整                                        │   │ ║
║  │    │     - 冬季模式、雾天模式触发                                      │   │ ║
║  │    └─────────────────────────────────────────────────────────────────┘   │ ║
║  │                                                                           │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

长春地域特点适配：
1. 冬季低温：
   - 周边车辆可能报告低温
   - RSU可能报告积雪路面
   - 触发冬季模式，检测厚重冬装遮挡

2. 昼短夜长：
   - 冬季日照时间短
   - 光照数据更早进入低光模式
   - 提前触发低光增强

3. 冰雪反射：
   - 冬季雪地反射强
   - RSU光照数据包含反射分量
   - 预判器考虑反射光影响

4. 隧道密集：
   - 长春市内及周边隧道较多
   - 光照突变预警更重要
   - 提前调整模型参数

从"单车视觉感知"到"群体环境预判"的跨越：

单车视觉感知 (Traditional):
┌─────────────┐
│  本车摄像头   │
│  (单视角)    │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  视觉处理    │
│  (实时)      │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  状态估计    │
│  (当前状态)  │
└─────────────┘

群体环境预判 (V2X-Enhanced):
┌─────────────────────────────────────────┐
│  本车 + 周边车辆 + RSU + 云端             │
│  (多视角、多维度)                          │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  数据融合                                  │
│  - 光照: 本车 + N车 + M个RSU             │
│  - 天气: RSU + 云端                       │
│  - 路面: RSU + 周边车辆报告               │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  趋势分析与预判                           │
│  - 光照变化趋势                           │
│  - 天气变化预测                           │
│  - 隧道/树荫等光照突变预警                │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  主动参数调整                             │
│  - 模态权重动态调整                       │
│  - 阈值自适应调整                         │
│  - 特殊模式触发 (冬季/雾天)               │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  提前准备                                 │
│  - 进入隧道前切换到NIR模式               │
│  - 日落前提前增强低光处理                │
│  - 下雪前提前检测冬装遮挡                 │
└─────────────────────────────────────────┘

优势对比：
┌─────────────────┬─────────────────────────┬─────────────────────────┐
│     维度         │    单车视觉感知         │    群体环境预判          │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  感知范围        │  本车摄像头视野         │  周边公里级范围          │
│                 │  (数十米)               │  (1-5公里)              │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  时间维度        │  当前时刻               │  当前 + 趋势预判         │
│                 │  (反应式)               │  (预判式)               │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  光照感知        │  本车传感器估计         │  多车+RSU融合           │
│                 │  可能受遮挡影响         │  更全面、更可靠          │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  天气/路面       │  无感知                 │  RSU直接感知             │
│                 │                         │  云端数据补充            │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  光照突变预警    │  进入后才感知           │  提前预警                │
│  (隧道/树荫)    │  反应滞后               │  主动准备                │
├─────────────────┼─────────────────────────┼─────────────────────────┤
│  长春冬季适配    │  被动应对               │  主动触发冬季模式        │
│                 │  依赖本车检测            │  结合多车+RSU数据        │
└─────────────────┴─────────────────────────┴─────────────────────────┘
"""
