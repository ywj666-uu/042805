import time
import threading
from typing import Optional, Dict
import platform
import numpy as np

try:
    import winsound
    WINSOUND_AVAILABLE = True
except ImportError:
    WINSOUND_AVAILABLE = False
    
try:
    import playsound
    PLAYSOUND_AVAILABLE = True
except ImportError:
    PLAYSOUND_AVAILABLE = False


class AlarmSystem:
    def __init__(self,
                 level1_duration: float = 3.0,
                 level2_duration: float = 5.0,
                 level3_duration: float = 10.0,
                 level1_freq: int = 1000,
                 level2_freq: int = 1500,
                 level3_freq: int = 2000,
                 enable_sound: bool = True):
        """
        初始化多级报警系统
        
        参数:
            level1_duration: 一级报警持续时间（秒）
            level2_duration: 二级报警持续时间（秒）
            level3_duration: 三级报警持续时间（秒）
            level1_freq: 一级报警频率（Hz）
            level2_freq: 二级报警频率（Hz）
            level3_freq: 三级报警频率（Hz）
            enable_sound: 是否启用声音报警
        """
        # 报警持续时间
        self.level_durations = {
            1: level1_duration,
            2: level2_duration,
            3: level3_duration
        }
        
        # 报警频率
        self.level_frequencies = {
            1: level1_freq,
            2: level2_freq,
            3: level3_freq
        }
        
        # 报警间隔（同级别连续报警之间的间隔）
        self.level_intervals = {
            1: 5.0,   # 一级报警间隔5秒
            2: 3.0,   # 二级报警间隔3秒
            3: 1.0    # 三级报警间隔1秒
        }
        
        # 报警模式定义
        # 模式: 持续响, 间隔响, 快速间隔响
        self.alarm_patterns = {
            1: {'type': 'intermittent', 'on_time': 0.2, 'off_time': 0.3},
            2: {'type': 'intermittent', 'on_time': 0.15, 'off_time': 0.15},
            3: {'type': 'continuous', 'on_time': 1.0, 'off_time': 0.0}
        }
        
        # 状态跟踪
        self.current_alarm_level = 0  # 0表示无报警
        self.alarm_active = False
        self.enable_sound = enable_sound
        
        # 报警历史记录
        self.alarm_history = []
        
        # 线程控制
        self._alarm_thread = None
        self._stop_thread = threading.Event()
        
        # 最后报警时间（用于控制报警间隔）
        self.last_alarm_time = {1: 0, 2: 0, 3: 0}
        
        # 平台信息
        self.platform = platform.system()
        
        # 报警级别描述
        self.LEVEL_DESCRIPTIONS = {
            0: 'No Alarm',
            1: 'Level 1: Mild Warning',
            2: 'Level 2: Moderate Warning',
            3: 'Level 3: Severe Warning'
        }
        
        self.LEVEL_COLORS = {
            0: (0, 255, 0),      # 绿色 - 正常
            1: (0, 255, 255),    # 青色 - 轻微
            2: (0, 165, 255),    # 橙色 - 中等
            3: (0, 0, 255)       # 红色 - 严重
        }
        
    def trigger_alarm(self, level: int) -> bool:
        """
        触发报警
        
        参数:
            level: 报警级别 (1, 2, 3)
            
        返回:
            是否成功触发报警
        """
        if level not in [1, 2, 3]:
            return False
            
        # 检查是否需要降级（如果当前级别高于请求级别）
        if self.current_alarm_level > level:
            # 保持较高的报警级别
            return True
            
        # 检查报警间隔（同级别）
        current_time = time.time()
        if level == self.current_alarm_level:
            interval = self.level_intervals.get(level, 0)
            if current_time - self.last_alarm_time.get(level, 0) < interval:
                return True  # 仍在间隔期内，不重复触发
                
        # 更新状态
        self.current_alarm_level = level
        self.alarm_active = True
        self.last_alarm_time[level] = current_time
        
        # 记录报警历史
        self.alarm_history.append({
            'timestamp': current_time,
            'level': level,
            'description': self.LEVEL_DESCRIPTIONS.get(level, 'Unknown')
        })
        
        # 启动声音报警线程
        if self.enable_sound:
            self._start_alarm_thread(level)
            
        return True
    
    def stop_alarm(self):
        """
        停止当前报警
        """
        self.alarm_active = False
        self.current_alarm_level = 0
        
        # 停止线程
        if self._stop_thread:
            self._stop_thread.set()
            
        # 等待线程结束
        if self._alarm_thread and self._alarm_thread.is_alive():
            self._alarm_thread.join(timeout=2.0)
            
        self._stop_thread.clear()
        
    def _start_alarm_thread(self, level: int):
        """
        启动报警声音线程
        
        参数:
            level: 报警级别
        """
        # 先停止之前的线程
        if self._alarm_thread and self._alarm_thread.is_alive():
            self._stop_thread.set()
            self._alarm_thread.join(timeout=1.0)
            
        self._stop_thread.clear()
        
        # 启动新线程
        self._alarm_thread = threading.Thread(
            target=self._alarm_sound_loop,
            args=(level,),
            daemon=True
        )
        self._alarm_thread.start()
        
    def _alarm_sound_loop(self, level: int):
        """
        报警声音循环（在线程中运行）
        
        参数:
            level: 报警级别
        """
        duration = self.level_durations.get(level, 3.0)
        frequency = self.level_frequencies.get(level, 1000)
        pattern = self.alarm_patterns.get(level, self.alarm_patterns[1])
        
        start_time = time.time()
        
        while time.time() - start_time < duration and not self._stop_thread.is_set():
            if pattern['type'] == 'continuous':
                # 持续响
                self._play_sound(frequency, pattern['on_time'] * 1000)
            else:
                # 间隔响
                # 响
                self._play_sound(frequency, pattern['on_time'] * 1000)
                
                # 检查是否需要停止
                if self._stop_thread.is_set():
                    break
                    
                # 停
                time.sleep(pattern['off_time'])
                
    def _play_sound(self, frequency: int, duration_ms: float):
        """
        播放声音
        
        参数:
            frequency: 频率（Hz）
            duration_ms: 持续时间（毫秒）
        """
        if self.platform == 'Windows' and WINSOUND_AVAILABLE:
            try:
                winsound.Beep(frequency, int(duration_ms))
            except Exception as e:
                print(f"Sound error: {e}")
        elif PLAYSOUND_AVAILABLE:
            # 非Windows系统可以使用playsound
            # 这里简化处理，实际项目中可以使用系统声音文件
            pass
        else:
            # 无法播放声音
            pass
            
    def update_alarm_level(self, new_level: int) -> Tuple[bool, str]:
        """
        更新报警级别（智能升级/降级）
        
        参数:
            new_level: 新的报警级别 (0-3)
            
        返回:
            (是否触发了报警, 状态描述)
        """
        if new_level == self.current_alarm_level:
            # 级别相同，检查是否需要继续报警
            if new_level > 0:
                # 检查是否超过持续时间
                return False, self.LEVEL_DESCRIPTIONS.get(new_level, 'Unknown')
            return False, self.LEVEL_DESCRIPTIONS[0]
            
        # 级别变化
        if new_level == 0:
            # 降级到无报警
            self.stop_alarm()
            return False, self.LEVEL_DESCRIPTIONS[0]
        else:
            # 升级或降级到其他级别
            # 策略：只能升级，不能自动降级
            # 或者：可以根据严重程度智能降级
            if new_level > self.current_alarm_level:
                # 升级
                self.trigger_alarm(new_level)
                return True, self.LEVEL_DESCRIPTIONS.get(new_level, 'Unknown')
            else:
                # 降级：保持当前级别，但可能调整强度
                # 这里选择保持较高的报警级别，不自动降级
                return False, self.LEVEL_DESCRIPTIONS.get(self.current_alarm_level, 'Unknown')
                
    def get_alarm_status(self) -> Dict:
        """
        获取当前报警状态
        
        返回:
            包含状态信息的字典
        """
        return {
            'current_level': self.current_alarm_level,
            'alarm_active': self.alarm_active,
            'description': self.LEVEL_DESCRIPTIONS.get(self.current_alarm_level, 'Unknown'),
            'color': self.LEVEL_COLORS.get(self.current_alarm_level, (255, 255, 255)),
            'history_count': len(self.alarm_history)
        }
    
    def get_alarm_history(self, max_count: int = 10) -> list:
        """
        获取报警历史
        
        参数:
            max_count: 最大返回数量
            
        返回:
            报警历史列表
        """
        return self.alarm_history[-max_count:]
    
    def reset(self):
        """
        重置报警系统
        """
        self.stop_alarm()
        self.alarm_history = []
        self.last_alarm_time = {1: 0, 2: 0, 3: 0}
        
    def __del__(self):
        """
        析构函数：确保线程被正确停止
        """
        self.stop_alarm()


class VisualAlarmIndicator:
    def __init__(self,
                 flash_speed_level1: float = 0.5,
                 flash_speed_level2: float = 0.3,
                 flash_speed_level3: float = 0.1):
        """
        初始化视觉报警指示器
        
        参数:
            flash_speed_level1: 一级报警闪烁速度（秒）
            flash_speed_level2: 二级报警闪烁速度（秒）
            flash_speed_level3: 三级报警闪烁速度（秒）
        """
        self.flash_speeds = {
            1: flash_speed_level1,
            2: flash_speed_level2,
            3: flash_speed_level3
        }
        
        # 闪烁状态
        self.flash_state = False
        self.last_flash_time = 0
        
        # 颜色定义
        self.COLORS = {
            0: (0, 255, 0),      # 绿色 - 正常
            1: (0, 255, 255),    # 青色 - 轻微
            2: (0, 165, 255),    # 橙色 - 中等
            3: (0, 0, 255)       # 红色 - 严重
        }
        
        self.BACKGROUND_COLORS = {
            0: (0, 50, 0),        # 深绿
            1: (0, 50, 50),       # 深青
            2: (0, 80, 120),      # 深橙
            3: (0, 0, 100)        # 深红
        }
        
    def update_flash(self, level: int) -> bool:
        """
        更新闪烁状态
        
        参数:
            level: 报警级别
            
        返回:
            当前闪烁状态（True表示亮，False表示灭）
        """
        if level == 0:
            self.flash_state = False
            return False
            
        current_time = time.time()
        flash_speed = self.flash_speeds.get(level, 0.5)
        
        if current_time - self.last_flash_time >= flash_speed:
            self.flash_state = not self.flash_state
            self.last_flash_time = current_time
            
        return self.flash_state
        
    def get_color(self, level: int, use_flash: bool = True) -> tuple:
        """
        获取当前应该显示的颜色
        
        参数:
            level: 报警级别
            use_flash: 是否使用闪烁效果
            
        返回:
            RGB颜色元组
        """
        if level == 0:
            return self.COLORS[0]
            
        if use_flash:
            flash_state = self.update_flash(level)
            if flash_state:
                return self.COLORS.get(level, (255, 255, 255))
            else:
                # 闪烁灭的时候显示背景色
                return self.BACKGROUND_COLORS.get(level, (0, 0, 0))
        else:
            return self.COLORS.get(level, (255, 255, 255))
            
    def get_background_color(self, level: int) -> tuple:
        """
        获取背景颜色
        
        参数:
            level: 报警级别
            
        返回:
            RGB颜色元组
        """
        return self.BACKGROUND_COLORS.get(level, (0, 0, 0))
        
    def reset(self):
        """
        重置状态
        """
        self.flash_state = False
        self.last_flash_time = 0
