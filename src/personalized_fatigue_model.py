"""
基于驾驶风格的个性化疲劳模型
实现自适应学习，根据不同驾驶员的习惯调整疲劳检测
"""

import os
import json
import time
import pickle
import threading
from typing import Dict, Optional, List, Tuple, Any, Callable
from dataclasses import dataclass, asdict
from enum import Enum
from collections import deque
from datetime import datetime
import copy

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import IsolationForest
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class DriverBehavior(Enum):
    """
    驾驶员行为类型
    """
    UNKNOWN = 'unknown'
    AGGRESSIVE = 'aggressive'      # 激进型
    CAUTIOUS = 'cautious'          # 谨慎型
    NORMAL = 'normal'              # 普通型
    FATIGUE_PRONE = 'fatigue_prone'  # 容易疲劳型


@dataclass
class DrivingSession:
    """
    驾驶会话数据
    """
    session_id: str
    start_time: float
    end_time: Optional[float] = None
    
    # 疲劳相关统计
    blink_count: int = 0
    blink_rate_avg: float = 0.0
    eye_openness_avg: float = 0.0
    eye_openness_std: float = 0.0
    
    # PERCLOS统计
    perclos_avg: float = 0.0
    perclos_max: float = 0.0
    
    # 哈欠统计
    yawn_count: int = 0
    yawn_rate: float = 0.0
    
    # 头部姿态
    head_pose_yaw_avg: float = 0.0
    head_pose_pitch_avg: float = 0.0
    head_pose_std: float = 0.0
    
    # 呼吸
    respiration_rate_avg: float = 0.0
    respiration_rate_std: float = 0.0
    
    # 疲劳事件
    fatigue_events: int = 0
    alarm_count: int = 0
    
    # 驾驶风格特征
    steering_changes: int = 0  # 转向变化次数（模拟）
    speed_variance: float = 0.0  # 速度方差（模拟）
    
    # 个性化阈值
    personal_eye_threshold: Optional[float] = None
    personal_perclos_threshold: Optional[float] = None
    
    # 会话质量
    quality_score: float = 0.0  # 数据质量评分


@dataclass
class DriverProfile:
    """
    驾驶员画像
    """
    driver_id: str
    created_time: float
    updated_time: float
    
    # 基本信息
    behavior_type: DriverBehavior = DriverBehavior.NORMAL
    
    # 个性化阈值（从历史数据学习）
    eye_ar_baseline: float = 0.35      # 基线EAR（正常睁眼）
    eye_ar_closed_threshold: float = 0.25  # 闭合阈值
    perclos_baseline: float = 0.05     # 基线PERCLOS
    perclos_threshold: float = 0.3      # PERCLOS阈值
    
    yawn_baseline: float = 0.0          # 基线哈欠频率
    yawn_threshold: float = 3.0          # 哈欠频率阈值（次/分钟）
    
    respiration_baseline: float = 16.0   # 基线呼吸频率
    
    # 统计数据
    total_sessions: int = 0
    total_driving_hours: float = 0.0
    
    # 驾驶习惯
    blink_rate_mean: float = 15.0        # 平均眨眼频率（次/分钟）
    blink_rate_std: float = 5.0           # 眨眼频率标准差
    
    eye_openness_mean: float = 0.8        # 平均睁开程度
    eye_openness_std: float = 0.1          # 睁开程度标准差
    
    # 疲劳模式
    fatigue_onset_minutes: float = 60.0   # 通常多长时间开始疲劳
    fatigue_patterns: Dict[str, float] = None
    
    # 适应度评分（数据越多，适应性越好）
    adaptation_score: float = 0.0          # 0.0-1.0
    
    # 最近会话
    recent_sessions: List[Dict] = None
    
    # 在线学习状态
    learning_rate: float = 0.1             # 学习率
    is_trained: bool = False
    
    def __post_init__(self):
        if self.fatigue_patterns is None:
            self.fatigue_patterns = {}
        if self.recent_sessions is None:
            self.recent_sessions = []
            
    def to_dict(self) -> Dict:
        """
        转换为字典
        """
        data = asdict(self)
        data['behavior_type'] = self.behavior_type.value
        return data
        
    @classmethod
    def from_dict(cls, data: Dict) -> 'DriverProfile':
        """
        从字典创建
        """
        if 'behavior_type' in data and isinstance(data['behavior_type'], str):
            data['behavior_type'] = DriverBehavior(data['behavior_type'])
        return cls(**data)


@dataclass
class RealTimeFeatures:
    """
    实时特征
    """
    timestamp: float
    
    # 眼部特征
    eye_ar_left: float = 0.0
    eye_ar_right: float = 0.0
    eye_ar_avg: float = 0.0
    eye_openness: float = 1.0
    is_eye_closed: bool = False
    
    # PERCLOS
    perclos: float = 0.0
    
    # 哈欠
    mouth_aspect_ratio: float = 0.0
    is_yawning: bool = False
    
    # 头部姿态
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    
    # 呼吸
    respiration_rate: float = 16.0
    respiration_phase: str = 'normal'
    
    # 其他
    confidence: float = 1.0


class PersonalizedThreshold:
    """
    个性化阈值计算器
    根据驾驶员历史数据动态调整阈值
    """
    
    def __init__(self, profile: DriverProfile):
        """
        初始化个性化阈值
        
        参数:
            profile: 驾驶员画像
        """
        self.profile = profile
        
        # 调整因子
        self._threshold_multipliers = {
            DriverBehavior.AGGRESSIVE: 0.9,     # 激进型：更敏感
            DriverBehavior.CAUTIOUS: 1.1,        # 谨慎型：较不敏感
            DriverBehavior.NORMAL: 1.0,          # 普通型
            DriverBehavior.FATIGUE_PRONE: 0.8,   # 易疲劳型：更敏感
            DriverBehavior.UNKNOWN: 1.0,
        }
        
    def get_eye_closed_threshold(self) -> float:
        """
        获取眼睛闭合阈值
        
        返回:
            个性化EAR阈值
        """
        if self.profile.personal_eye_threshold is not None:
            return self.profile.personal_eye_threshold
            
        # 基于基线计算
        baseline = self.profile.eye_ar_baseline
        threshold = baseline * 0.7  # 基线的70%
        
        # 应用行为类型调整
        multiplier = self._threshold_multipliers.get(
            self.profile.behavior_type, 1.0
        )
        
        # 最小阈值保护
        final_threshold = max(0.15, min(0.35, threshold * multiplier))
        
        return final_threshold
        
    def get_perclos_threshold(self) -> float:
        """
        获取PERCLOS阈值
        """
        if self.profile.personal_perclos_threshold is not None:
            return self.profile.personal_perclos_threshold
            
        # 基于基线计算
        baseline = self.profile.perclos_baseline
        # 比基线高的部分作为阈值
        threshold = baseline + 0.2
        
        # 应用行为类型调整
        multiplier = self._threshold_multipliers.get(
            self.profile.behavior_type, 1.0
        )
        
        final_threshold = max(0.15, min(0.5, threshold * multiplier))
        
        return final_threshold
        
    def get_yawn_threshold(self) -> float:
        """
        获取哈欠频率阈值
        """
        baseline = self.profile.yawn_baseline
        # 比基线高
        threshold = baseline + 2.0
        
        return max(2.0, min(10.0, threshold))
        
    def get_fatigue_onset_time(self) -> float:
        """
        获取疲劳开始时间（分钟）
        """
        return self.profile.fatigue_onset_minutes
        
    def adapt_to_recent_data(self,
                               recent_eye_ars: List[float],
                               recent_perclos: List[float],
                               confidence: float = 0.5):
        """
        根据最近数据自适应调整
        
        参数:
            recent_eye_ars: 最近的EAR值
            recent_perclos: 最近的PERCLOS值
            confidence: 置信度
        """
        if len(recent_eye_ars) < 10 or confidence < 0.3:
            return
            
        # 计算最近的睁眼基线
        # 只取高值（睁眼状态）
        sorted_ars = sorted(recent_eye_ars, reverse=True)
        high_ars = sorted_ars[:max(3, len(sorted_ars) // 3)]
        recent_baseline = sum(high_ars) / len(high_ars)
        
        # 学习率衰减
        lr = self.profile.learning_rate * confidence
        
        # 更新基线（移动平均）
        self.profile.eye_ar_baseline = (
            self.profile.eye_ar_baseline * (1 - lr) +
            recent_baseline * lr
        )
        
        # 更新PERCLOS基线
        if len(recent_perclos) > 10:
            # 取低值（正常状态）
            sorted_perclos = sorted(recent_perclos)
            low_perclos = sorted_perclos[:max(5, len(sorted_perclos) // 3)]
            recent_perclos_baseline = sum(low_perclos) / len(low_perclos)
            
            self.profile.perclos_baseline = (
                self.profile.perclos_baseline * (1 - lr) +
                recent_perclos_baseline * lr
            )
            
        # 增加适应度评分
        self.profile.adaptation_score = min(
            1.0,
            self.profile.adaptation_score + lr * 0.01
        )


class OnlineLearner:
    """
    在线学习器
    实时学习驾驶员的个性化模式
    """
    
    def __init__(self,
                 profile: DriverProfile,
                 window_size: int = 300,  # 5分钟@1fps
                 update_interval: int = 60):  # 每60帧更新一次
        """
        初始化在线学习器
        
        参数:
            profile: 驾驶员画像
            window_size: 滑动窗口大小
            update_interval: 更新间隔（帧）
        """
        self.profile = profile
        self.window_size = window_size
        self.update_interval = update_interval
        
        # 数据缓冲区
        self._feature_buffer: deque = deque(maxlen=window_size)
        self._frame_count = 0
        
        # 眨眼检测
        self._last_eye_state = True  # 假设睁眼
        self._blink_timestamps: deque = deque(maxlen=100)
        
        # 阈值计算器
        self._threshold_calculator = PersonalizedThreshold(profile)
        
        # 锁
        self._lock = threading.Lock()
        
    def add_feature(self, feature: RealTimeFeatures):
        """
        添加实时特征
        
        参数:
            feature: 实时特征
        """
        with self._lock:
            self._feature_buffer.append(feature)
            self._frame_count += 1
            
            # 检测眨眼
            self._detect_blink(feature)
            
            # 定期更新
            if self._frame_count % self.update_interval == 0:
                self._update_profile()
                
    def _detect_blink(self, feature: RealTimeFeatures):
        """
        检测眨眼
        """
        current_state = not feature.is_eye_closed
        
        # 从睁眼到闭眼：眨眼开始
        if self._last_eye_state and not current_state:
            pass  # 眨眼开始
            
        # 从闭眼到睁眼：眨眼完成
        elif not self._last_eye_state and current_state:
            self._blink_timestamps.append(time.time())
            
        self._last_eye_state = current_state
        
    def _update_profile(self):
        """
        更新驾驶员画像
        """
        if len(self._feature_buffer) < 60:  # 至少60帧
            return
            
        features = list(self._feature_buffer)
        
        # 1. 更新EAR基线
        eye_ars = [f.eye_ar_avg for f in features if f.eye_ar_avg > 0]
        if len(eye_ars) >= 30:
            # 取前25%作为睁眼基线
            sorted_ars = sorted(eye_ars, reverse=True)
            top_count = max(10, len(sorted_ars) // 4)
            top_ars = sorted_ars[:top_count]
            avg_top = sum(top_ars) / len(top_ars)
            
            # 移动平均更新
            lr = self.profile.learning_rate
            self.profile.eye_ar_baseline = (
                self.profile.eye_ar_baseline * (1 - lr) +
                avg_top * lr
            )
            
        # 2. 更新眨眼频率
        if len(self._blink_timestamps) >= 3:
            timestamps = list(self._blink_timestamps)
            if len(timestamps) >= 2:
                duration = timestamps[-1] - timestamps[0]
                if duration > 0:
                    blink_rate = (len(timestamps) - 1) / duration * 60  # 次/分钟
                    
                    # 更新统计
                    self.profile.blink_rate_mean = (
                        self.profile.blink_rate_mean * 0.9 +
                        blink_rate * 0.1
                    )
                    
                    # 计算标准差
                    if len(timestamps) >= 3:
                        intervals = [timestamps[i] - timestamps[i-1] 
                                    for i in range(1, len(timestamps))]
                        self.profile.blink_rate_std = float(np.std(intervals) * 60 if NUMPY_AVAILABLE else 5.0)
                        
        # 3. 更新PERCLOS统计
        perclos_values = [f.perclos for f in features]
        if len(perclos_values) >= 30:
            # 取低值作为基线
            sorted_perclos = sorted(perclos_values)
            low_count = max(10, len(sorted_perclos) // 4)
            low_perclos = sorted_perclos[:low_count]
            avg_low = sum(low_perclos) / len(low_perclos)
            
            self.profile.perclos_baseline = (
                self.profile.perclos_baseline * 0.95 +
                avg_low * 0.05
            )
            
        # 4. 增加适应度
        self.profile.adaptation_score = min(
            1.0,
            self.profile.adaptation_score + 0.001
        )
        
        # 5. 更新时间
        self.profile.updated_time = time.time()
        
    def get_personalized_thresholds(self) -> Dict[str, float]:
        """
        获取个性化阈值
        
        返回:
            阈值字典
        """
        return {
            'eye_closed_threshold': self._threshold_calculator.get_eye_closed_threshold(),
            'perclos_threshold': self._threshold_calculator.get_perclos_threshold(),
            'yawn_threshold': self._threshold_calculator.get_yawn_threshold(),
            'adaptation_score': self.profile.adaptation_score
        }
        
    def detect_fatigue_onset(self, current_features: RealTimeFeatures) -> Tuple[bool, float, str]:
        """
        检测疲劳开始
        
        参数:
            current_features: 当前特征
            
        返回:
            (是否检测到疲劳, 置信度, 原因)
        """
        reasons = []
        confidence = 0.0
        
        # 1. 检查PERCLOS
        perclos_threshold = self._threshold_calculator.get_perclos_threshold()
        if current_features.perclos > perclos_threshold:
            reasons.append(f"PERCLOS={current_features.perclos:.1%} > 阈值={perclos_threshold:.1%}")
            confidence += 0.4
            
        # 2. 检查EAR
        eye_threshold = self._threshold_calculator.get_eye_closed_threshold()
        if current_features.eye_ar_avg < eye_threshold and current_features.eye_ar_avg > 0:
            reasons.append(f"EAR={current_features.eye_ar_avg:.3f} < 阈值={eye_threshold:.3f}")
            confidence += 0.3
            
        # 3. 检查哈欠（简化）
        if current_features.is_yawning:
            reasons.append("检测到哈欠")
            confidence += 0.2
            
        # 4. 检查头部姿态（低头）
        if current_features.head_pitch > 15:
            reasons.append(f"头部低头={current_features.head_pitch:.1f}°")
            confidence += 0.2
            
        # 5. 检查呼吸
        resp_low = self.profile.respiration_baseline * 0.7
        resp_high = self.profile.respiration_baseline * 1.5
        if current_features.respiration_rate < resp_low or current_features.respiration_rate > resp_high:
            reasons.append(f"呼吸异常={current_features.respiration_rate:.1f}次/分钟")
            confidence += 0.15
            
        # 置信度限制
        confidence = min(1.0, confidence)
        
        return confidence > 0.3, confidence, "；".join(reasons) if reasons else "正常"


class DriverProfileManager:
    """
    驾驶员画像管理器
    管理多个驾驶员的画像，支持保存和加载
    """
    
    DEFAULT_PROFILE_DIR = "driver_profiles"
    
    def __init__(self, profile_dir: str = None):
        """
        初始化管理器
        
        参数:
            profile_dir: 画像保存目录
        """
        self.profile_dir = profile_dir or self.DEFAULT_PROFILE_DIR
        os.makedirs(self.profile_dir, exist_ok=True)
        
        # 当前活动的驾驶员
        self._active_driver_id: Optional[str] = None
        self._active_profile: Optional[DriverProfile] = None
        self._active_learner: Optional[OnlineLearner] = None
        
        # 已加载的画像缓存
        self._profile_cache: Dict[str, DriverProfile] = {}
        
        print(f"[驾驶员画像管理] 初始化完成，目录: {self.profile_dir}")
        
    def create_profile(self, driver_id: str) -> DriverProfile:
        """
        创建新的驾驶员画像
        
        参数:
            driver_id: 驾驶员ID
            
        返回:
            新的驾驶员画像
        """
        now = time.time()
        
        profile = DriverProfile(
            driver_id=driver_id,
            created_time=now,
            updated_time=now,
            behavior_type=DriverBehavior.NORMAL,
            eye_ar_baseline=0.35,
            eye_ar_closed_threshold=0.25,
            perclos_baseline=0.05,
            perclos_threshold=0.3,
            respiration_baseline=16.0,
            total_sessions=0,
            adaptation_score=0.0,
            learning_rate=0.1,
            is_trained=False
        )
        
        # 缓存
        self._profile_cache[driver_id] = profile
        
        # 保存
        self._save_profile(profile)
        
        print(f"[驾驶员画像管理] 创建新画像: {driver_id}")
        
        return profile
        
    def load_profile(self, driver_id: str) -> Optional[DriverProfile]:
        """
        加载驾驶员画像
        
        参数:
            driver_id: 驾驶员ID
            
        返回:
            驾驶员画像（不存在返回None）
        """
        # 检查缓存
        if driver_id in self._profile_cache:
            return self._profile_cache[driver_id]
            
        # 从文件加载
        profile_path = os.path.join(self.profile_dir, f"{driver_id}.json")
        
        if not os.path.exists(profile_path):
            # 尝试pickle格式
            pickle_path = os.path.join(self.profile_dir, f"{driver_id}.pkl")
            if os.path.exists(pickle_path):
                try:
                    with open(pickle_path, 'rb') as f:
                        profile = pickle.load(f)
                        self._profile_cache[driver_id] = profile
                        return profile
                except Exception:
                    pass
            return None
            
        try:
            with open(profile_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                profile = DriverProfile.from_dict(data)
                self._profile_cache[driver_id] = profile
                return profile
        except Exception as e:
            print(f"[驾驶员画像管理] 加载失败: {e}")
            return None
            
    def _save_profile(self, profile: DriverProfile):
        """
        保存驾驶员画像
        """
        profile_path = os.path.join(self.profile_dir, f"{profile.driver_id}.json")
        
        try:
            with open(profile_path, 'w', encoding='utf-8') as f:
                json.dump(profile.to_dict(), f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[驾驶员画像管理] 保存失败: {e}")
            
    def activate_driver(self, driver_id: str) -> Tuple[OnlineLearner, DriverProfile]:
        """
        激活驾驶员（切换到该驾驶员）
        
        参数:
            driver_id: 驾驶员ID
            
        返回:
            (在线学习器, 驾驶员画像)
        """
        # 加载或创建画像
        profile = self.load_profile(driver_id)
        
        if profile is None:
            profile = self.create_profile(driver_id)
            
        # 保存当前活动驾驶员
        if self._active_profile is not None:
            self._save_profile(self._active_profile)
            
        # 激活新驾驶员
        self._active_driver_id = driver_id
        self._active_profile = profile
        
        # 创建在线学习器
        self._active_learner = OnlineLearner(profile)
        
        print(f"[驾驶员画像管理] 激活驾驶员: {driver_id}")
        print(f"[驾驶员画像管理] 适应度评分: {profile.adaptation_score:.1%}")
        
        return self._active_learner, self._active_profile
        
    def save_active_profile(self):
        """
        保存当前活动的驾驶员画像
        """
        if self._active_profile is not None:
            self._active_profile.updated_time = time.time()
            self._save_profile(self._active_profile)
            print(f"[驾驶员画像管理] 保存画像: {self._active_driver_id}")
            
    def get_active_learner(self) -> Optional[OnlineLearner]:
        """
        获取当前活动的在线学习器
        """
        return self._active_learner
        
    def get_active_profile(self) -> Optional[DriverProfile]:
        """
        获取当前活动的驾驶员画像
        """
        return self._active_profile
        
    def list_drivers(self) -> List[str]:
        """
        列出所有已保存的驾驶员
        
        返回:
            驾驶员ID列表
        """
        drivers = []
        
        for filename in os.listdir(self.profile_dir):
            if filename.endswith('.json'):
                driver_id = filename[:-5]
                drivers.append(driver_id)
            elif filename.endswith('.pkl'):
                driver_id = filename[:-4]
                if driver_id not in drivers:
                    drivers.append(driver_id)
                    
        return drivers
        
    def delete_profile(self, driver_id: str) -> bool:
        """
        删除驾驶员画像
        
        参数:
            driver_id: 驾驶员ID
            
        返回:
            是否成功
        """
        json_path = os.path.join(self.profile_dir, f"{driver_id}.json")
        pickle_path = os.path.join(self.profile_dir, f"{driver_id}.pkl")
        
        deleted = False
        
        if os.path.exists(json_path):
            os.remove(json_path)
            deleted = True
            
        if os.path.exists(pickle_path):
            os.remove(pickle_path)
            deleted = True
            
        if driver_id in self._profile_cache:
            del self._profile_cache[driver_id]
            
        if self._active_driver_id == driver_id:
            self._active_driver_id = None
            self._active_profile = None
            self._active_learner = None
            
        if deleted:
            print(f"[驾驶员画像管理] 删除画像: {driver_id}")
            
        return deleted


class PersonalizedFatigueDetector:
    """
    个性化疲劳检测器
    结合驾驶员画像进行疲劳检测
    """
    
    def __init__(self,
                 profile_manager: DriverProfileManager = None,
                 default_driver_id: str = "default"):
        """
        初始化个性化疲劳检测器
        
        参数:
            profile_manager: 画像管理器
            default_driver_id: 默认驾驶员ID
        """
        self.profile_manager = profile_manager or DriverProfileManager()
        
        # 激活默认驾驶员
        self.learner, self.profile = self.profile_manager.activate_driver(default_driver_id)
        
        # 当前状态
        self._current_fatigue_level = 0
        self._confidence = 0.0
        self._reason = ""
        
        # 回调
        self._on_fatigue_callbacks: List[Callable] = []
        
        print("[个性化疲劳检测] 初始化完成")
        
    def switch_driver(self, driver_id: str):
        """
        切换驾驶员
        
        参数:
            driver_id: 驾驶员ID
        """
        self.learner, self.profile = self.profile_manager.activate_driver(driver_id)
        
    def process_frame(self,
                       eye_ar: float,
                       perclos: float,
                       is_yawning: bool = False,
                       head_pitch: float = 0.0,
                       head_yaw: float = 0.0,
                       respiration_rate: float = 16.0,
                       confidence: float = 1.0) -> Tuple[int, float, str]:
        """
        处理单帧
        
        参数:
            eye_ar: 眼睛纵横比
            perclos: PERCLOS值
            is_yawning: 是否打哈欠
            head_pitch: 头部俯仰角
            head_yaw: 头部偏航角
            respiration_rate: 呼吸频率
            confidence: 检测置信度
            
        返回:
            (疲劳等级, 置信度, 原因)
        """
        # 创建实时特征
        feature = RealTimeFeatures(
            timestamp=time.time(),
            eye_ar_avg=eye_ar,
            eye_ar_left=eye_ar,
            eye_ar_right=eye_ar,
            eye_openness=1.0 if eye_ar > 0.3 else 0.5 if eye_ar > 0.2 else 0.0,
            is_eye_closed=eye_ar < 0.2,
            perclos=perclos,
            is_yawning=is_yawning,
            head_pitch=head_pitch,
            head_yaw=head_yaw,
            respiration_rate=respiration_rate,
            confidence=confidence
        )
        
        # 添加到在线学习器
        if self.learner is not None:
            self.learner.add_feature(feature)
            
            # 检测疲劳
            is_fatigue, conf, reason = self.learner.detect_fatigue_onset(feature)
            
            # 确定疲劳等级
            if is_fatigue:
                if conf > 0.7:
                    level = 3  # 高风险
                elif conf > 0.4:
                    level = 2  # 中风险
                else:
                    level = 1  # 低风险
            else:
                level = 0
                
            self._current_fatigue_level = level
            self._confidence = conf
            self._reason = reason
            
            # 触发回调
            if level > 0:
                for callback in self._on_fatigue_callbacks:
                    try:
                        callback(level, conf, reason)
                    except Exception:
                        pass
                        
            return level, conf, reason
            
        return 0, 0.0, "未初始化"
        
    def get_personalized_thresholds(self) -> Dict[str, float]:
        """
        获取个性化阈值
        """
        if self.learner is not None:
            return self.learner.get_personalized_thresholds()
        return {}
        
    def get_adaptation_status(self) -> Dict:
        """
        获取适应状态
        """
        if self.profile is None:
            return {
                'adaptation_score': 0.0,
                'status': '未初始化',
                'total_sessions': 0
            }
            
        score = self.profile.adaptation_score
        
        if score < 0.2:
            status = '新驾驶员（数据不足）'
        elif score < 0.5:
            status = '学习中（正在适应）'
        elif score < 0.8:
            status = '已适应（个性化检测）'
        else:
            status = '高度适应（精确检测）'
            
        return {
            'adaptation_score': score,
            'status': status,
            'driver_id': self.profile.driver_id,
            'behavior_type': self.profile.behavior_type.value,
            'total_sessions': self.profile.total_sessions,
            'eye_baseline': self.profile.eye_ar_baseline,
            'perclos_baseline': self.profile.perclos_baseline
        }
        
    def on_fatigue_detected(self, callback: Callable):
        """
        注册疲劳检测回调
        
        参数:
            callback: 回调函数，接收 (level, confidence, reason)
        """
        self._on_fatigue_callbacks.append(callback)
        
    def save(self):
        """
        保存当前状态
        """
        self.profile_manager.save_active_profile()


class PersonalizationDemo:
    """
    个性化疲劳模型演示
    """
    
    @staticmethod
    def run_demo():
        """
        运行演示
        """
        print("\n" + "=" * 60)
        print("          个性化疲劳模型演示")
        print("=" * 60)
        
        # 创建管理器
        manager = DriverProfileManager()
        
        # 列出现有驾驶员
        existing = manager.list_drivers()
        if existing:
            print(f"\n现有驾驶员: {existing}")
        else:
            print("\n暂无已保存的驾驶员")
            
        # 创建新驾驶员
        driver_id = "driver_test_001"
        print(f"\n创建/加载驾驶员: {driver_id}")
        
        # 创建个性化检测器
        detector = PersonalizedFatigueDetector(manager, driver_id)
        
        # 显示适应状态
        status = detector.get_adaptation_status()
        print(f"\n当前适应状态:")
        print(f"  驾驶员ID: {status['driver_id']}")
        print(f"  行为类型: {status['behavior_type']}")
        print(f"  适应度评分: {status['adaptation_score']:.1%}")
        print(f"  状态: {status['status']}")
        
        # 显示个性化阈值
        thresholds = detector.get_personalized_thresholds()
        print(f"\n个性化阈值:")
        for key, value in thresholds.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
                
        # 模拟一些数据
        print(f"\n模拟数据学习...")
        
        # 模拟正常驾驶数据
        for i in range(100):
            # 模拟正常状态
            eye_ar = 0.32 + np.random.normal(0, 0.03) if NUMPY_AVAILABLE else 0.32
            perclos = 0.05 + np.random.uniform(0, 0.1) if NUMPY_AVAILABLE else 0.08
            
            level, conf, reason = detector.process_frame(
                eye_ar=eye_ar,
                perclos=perclos,
                is_yawning=False,
                head_pitch=0.0,
                respiration_rate=16.0
            )
            
            if level > 0:
                print(f"  帧{i}: 疲劳等级={level}, 置信度={conf:.1%}, 原因={reason}")
                
        # 模拟疲劳状态
        print(f"\n模拟疲劳状态...")
        for i in range(50):
            # 模拟疲劳：低EAR、高PERCLOS
            eye_ar = 0.2 + np.random.normal(0, 0.02) if NUMPY_AVAILABLE else 0.2
            perclos = 0.35 + np.random.uniform(0, 0.15) if NUMPY_AVAILABLE else 0.38
            head_pitch = 15.0 + np.random.normal(0, 3) if NUMPY_AVAILABLE else 15.0
            
            level, conf, reason = detector.process_frame(
                eye_ar=eye_ar,
                perclos=perclos,
                is_yawning=i % 20 == 0,
                head_pitch=head_pitch,
                respiration_rate=10.0  # 呼吸变慢
            )
            
            if level > 0:
                print(f"  帧{i}: 疲劳等级={level}, 置信度={conf:.1%}, 原因={reason}")
                
        # 保存
        detector.save()
        
        # 显示更新后的状态
        status = detector.get_adaptation_status()
        print(f"\n更新后的适应状态:")
        print(f"  适应度评分: {status['adaptation_score']:.1%}")
        
        print("\n" + "=" * 60)
        print("演示完成")
        print("=" * 60)


if __name__ == "__main__":
    PersonalizationDemo.run_demo()
