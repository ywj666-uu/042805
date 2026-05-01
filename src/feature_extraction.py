import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import deque
import time


class FeatureExtractor:
    def __init__(self,
                 feature_dimension: int = 64,
                 history_window: int = 300):
        """
        初始化特征提取器
        
        参数:
            feature_dimension: 特征向量维度
            history_window: 历史数据窗口大小（帧数）
        """
        self.feature_dimension = feature_dimension
        self.history_window = history_window
        
        # 历史数据存储
        self.ear_history = deque(maxlen=history_window)
        self.perclos_history = deque(maxlen=history_window)
        self.mouth_ratio_history = deque(maxlen=history_window)
        self.yawn_frequency_history = deque(maxlen=history_window)
        self.head_pose_history = deque(maxlen=history_window)
        
        # 时间戳跟踪
        self.timestamps = deque(maxlen=history_window)
        
    def extract_features(self,
                         ear: float,
                         perclos: float,
                         mouth_ratio: float,
                         yawn_frequency: float,
                         head_pose: Optional[Dict[str, float]],
                         is_eye_closed: bool,
                         is_yawning: bool,
                         is_abnormal_pose: bool) -> np.ndarray:
        """
        提取当前帧的特征向量
        
        参数:
            ear: 眼睛纵横比
            perclos: PERCLOS值
            mouth_ratio: 嘴巴张开比例
            yawn_frequency: 哈欠频率
            head_pose: 头部姿态角度字典 {'yaw', 'pitch', 'roll'}
            is_eye_closed: 是否连续闭眼
            is_yawning: 是否正在打哈欠
            is_abnormal_pose: 是否为异常头部姿态
            
        返回:
            特征向量 numpy array
        """
        # 记录当前数据
        self.ear_history.append(ear)
        self.perclos_history.append(perclos)
        self.mouth_ratio_history.append(mouth_ratio)
        self.yawn_frequency_history.append(yawn_frequency)
        
        if head_pose is not None:
            self.head_pose_history.append([
                head_pose.get('yaw', 0.0),
                head_pose.get('pitch', 0.0),
                head_pose.get('roll', 0.0)
            ])
        
        self.timestamps.append(time.time())
        
        # 构建特征向量
        features = []
        
        # 1. 瞬时特征（当前值）
        features.extend(self._extract_instant_features(
            ear, perclos, mouth_ratio, yawn_frequency, head_pose
        ))
        
        # 2. 统计特征（基于历史数据）
        features.extend(self._extract_statistical_features())
        
        # 3. 状态特征（布尔值转换为数值）
        features.extend(self._extract_state_features(
            is_eye_closed, is_yawning, is_abnormal_pose
        ))
        
        # 4. 趋势特征（变化率）
        features.extend(self._extract_trend_features())
        
        # 转换为numpy数组并进行归一化
        features_array = np.array(features, dtype=np.float32)
        
        # 填充或截断到指定维度
        if len(features_array) < self.feature_dimension:
            features_array = np.pad(
                features_array, 
                (0, self.feature_dimension - len(features_array)),
                mode='constant'
            )
        elif len(features_array) > self.feature_dimension:
            features_array = features_array[:self.feature_dimension]
            
        return features_array
    
    def _extract_instant_features(self,
                                  ear: float,
                                  perclos: float,
                                  mouth_ratio: float,
                                  yawn_frequency: float,
                                  head_pose: Optional[Dict[str, float]]) -> List[float]:
        """
        提取瞬时特征
        
        参数:
            各检测模块的当前值
            
        返回:
            瞬时特征列表
        """
        features = []
        
        # 眼睛相关特征
        features.append(float(ear))  # 当前EAR
        features.append(float(perclos))  # 当前PERCLOS
        
        # 嘴巴/哈欠相关特征
        features.append(float(mouth_ratio))  # 当前嘴巴比例
        features.append(float(yawn_frequency))  # 当前哈欠频率
        
        # 头部姿态特征
        if head_pose is not None:
            features.append(float(head_pose.get('yaw', 0.0)))
            features.append(float(head_pose.get('pitch', 0.0)))
            features.append(float(head_pose.get('roll', 0.0)))
            
            # 计算姿态异常程度（与阈值的比值）
            yaw_threshold = 25.0
            pitch_threshold = 20.0
            
            yaw_anomaly = abs(head_pose.get('yaw', 0.0)) / yaw_threshold
            pitch_anomaly = abs(head_pose.get('pitch', 0.0)) / pitch_threshold
            
            features.append(float(yaw_anomaly))
            features.append(float(pitch_anomaly))
        else:
            # 如果无法估计姿态，填充默认值
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            
        return features
    
    def _extract_statistical_features(self) -> List[float]:
        """
        提取统计特征（基于历史数据）
        
        返回:
            统计特征列表
        """
        features = []
        
        # 统计函数：均值、标准差、最小值、最大值、中位数
        stat_functions = [
            ('mean', np.mean),
            ('std', np.std),
            ('min', np.min),
            ('max', np.max),
            ('median', np.median)
        ]
        
        # 对EAR计算统计特征
        if len(self.ear_history) >= 2:
            ear_array = np.array(self.ear_history)
            for name, func in stat_functions:
                features.append(float(func(ear_array)))
        else:
            features.extend([0.0] * len(stat_functions))
            
        # 对PERCLOS计算统计特征
        if len(self.perclos_history) >= 2:
            perclos_array = np.array(self.perclos_history)
            for name, func in stat_functions:
                features.append(float(func(perclos_array)))
        else:
            features.extend([0.0] * len(stat_functions))
            
        # 对嘴巴比例计算统计特征
        if len(self.mouth_ratio_history) >= 2:
            mouth_array = np.array(self.mouth_ratio_history)
            for name, func in stat_functions:
                features.append(float(func(mouth_array)))
        else:
            features.extend([0.0] * len(stat_functions))
            
        # 对哈欠频率计算统计特征
        if len(self.yawn_frequency_history) >= 2:
            yawn_array = np.array(self.yawn_frequency_history)
            for name, func in stat_functions:
                features.append(float(func(yawn_array)))
        else:
            features.extend([0.0] * len(stat_functions))
            
        # 对头部姿态计算统计特征
        if len(self.head_pose_history) >= 2:
            pose_array = np.array(self.head_pose_history)
            # 对每个角度（yaw, pitch, roll）计算统计特征
            for i in range(3):  # yaw, pitch, roll
                angle_array = pose_array[:, i]
                for name, func in stat_functions:
                    features.append(float(func(angle_array)))
        else:
            features.extend([0.0] * (3 * len(stat_functions)))
            
        return features
    
    def _extract_state_features(self,
                                is_eye_closed: bool,
                                is_yawning: bool,
                                is_abnormal_pose: bool) -> List[float]:
        """
        提取状态特征（将布尔值转换为数值特征）
        
        参数:
            各状态布尔值
            
        返回:
            状态特征列表
        """
        features = []
        
        # 直接转换为浮点数
        features.append(1.0 if is_eye_closed else 0.0)
        features.append(1.0 if is_yawning else 0.0)
        features.append(1.0 if is_abnormal_pose else 0.0)
        
        # 计算组合状态特征
        # 多个异常同时出现的情况
        any_abnormal = is_eye_closed or is_yawning or is_abnormal_pose
        multiple_abnormal = sum([is_eye_closed, is_yawning, is_abnormal_pose]) >= 2
        
        features.append(1.0 if any_abnormal else 0.0)
        features.append(1.0 if multiple_abnormal else 0.0)
        
        return features
    
    def _extract_trend_features(self) -> List[float]:
        """
        提取趋势特征（计算变化率）
        
        返回:
            趋势特征列表
        """
        features = []
        
        # 计算各指标的变化率（最近N帧的变化）
        trend_window = min(30, len(self.ear_history))
        
        if trend_window >= 2:
            # EAR变化率
            ear_recent = list(self.ear_history)[-trend_window:]
            ear_trend = self._calculate_trend(ear_recent)
            features.append(float(ear_trend))
            
            # PERCLOS变化率
            perclos_recent = list(self.perclos_history)[-trend_window:]
            perclos_trend = self._calculate_trend(perclos_recent)
            features.append(float(perclos_trend))
            
            # 嘴巴比例变化率
            mouth_recent = list(self.mouth_ratio_history)[-trend_window:]
            mouth_trend = self._calculate_trend(mouth_recent)
            features.append(float(mouth_trend))
            
            # 哈欠频率变化率
            yawn_recent = list(self.yawn_frequency_history)[-trend_window:]
            yawn_trend = self._calculate_trend(yawn_recent)
            features.append(float(yawn_trend))
        else:
            features.extend([0.0] * 4)
            
        return features
    
    def _calculate_trend(self, values: List[float]) -> float:
        """
        计算数值序列的趋势（使用线性回归斜率）
        
        参数:
            values: 数值列表
            
        返回:
            趋势斜率（正值表示上升，负值表示下降）
        """
        if len(values) < 2:
            return 0.0
            
        x = np.arange(len(values))
        y = np.array(values)
        
        # 计算线性回归斜率
        try:
            slope, _ = np.polyfit(x, y, 1)
            return float(slope)
        except:
            return 0.0
            
    def reset(self):
        """
        重置特征提取器状态
        """
        self.ear_history.clear()
        self.perclos_history.clear()
        self.mouth_ratio_history.clear()
        self.yawn_frequency_history.clear()
        self.head_pose_history.clear()
        self.timestamps.clear()
        
    def get_feature_info(self) -> Dict[str, int]:
        """
        获取特征维度信息
        
        返回:
            特征信息字典
        """
        return {
            'total_dimension': self.feature_dimension,
            'instant_features': 12,  # 约数
            'statistical_features': 95,  # 约数
            'state_features': 5,
            'trend_features': 4
        }
