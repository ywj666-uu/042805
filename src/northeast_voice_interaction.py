"""
方言/本地化语音交互指令模块（东北话模式）
针对长春本地用户，提供东北话唤醒词和语音反馈
"""

import time
import threading
import random
import re
from typing import Dict, Optional, List, Tuple, Callable, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque

try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

try:
    import winsound
    WINSOUND_AVAILABLE = True
except ImportError:
    WINSOUND_AVAILABLE = False


class VoiceCommand(Enum):
    """
    语音命令枚举
    """
    UNKNOWN = 'unknown'
    
    # 系统控制
    START_MONITORING = 'start_monitoring'    # 开始监测
    STOP_MONITORING = 'stop_monitoring'      # 停止监测
    PAUSE_MONITORING = 'pause_monitoring'    # 暂停监测
    RESUME_MONITORING = 'resume_monitoring'  # 恢复监测
    
    # 查询状态
    QUERY_STATUS = 'query_status'            # 查询状态
    QUERY_FATIGUE = 'query_fatigue'          # 查询疲劳状态
    QUERY_RESPIRATION = 'query_respiration'  # 查询呼吸状态
    
    # 报警控制
    SNOOZE_ALARM = 'snooze_alarm'            # 暂时关闭报警
    DISABLE_ALARM = 'disable_alarm'          # 禁用报警
    ENABLE_ALARM = 'enable_alarm'            # 启用报警
    
    # 设置调整
    INCREASE_SENSITIVITY = 'increase_sensitivity'  # 提高灵敏度
    DECREASE_SENSITIVITY = 'decrease_sensitivity'  # 降低灵敏度
    RESET_SETTINGS = 'reset_settings'        # 重置设置
    
    # 音量控制
    VOLUME_UP = 'volume_up'                  # 音量加
    VOLUME_DOWN = 'volume_down'              # 音量减
    MUTE = 'mute'                             # 静音
    UNMUTE = 'unmute'                         # 取消静音
    
    # 确认/取消
    CONFIRM = 'confirm'                       # 确认
    CANCEL = 'cancel'                         # 取消
    
    # 帮助
    HELP = 'help'                             # 帮助


@dataclass
class VoiceCommandResult:
    """
    语音命令结果
    """
    command: VoiceCommand = VoiceCommand.UNKNOWN
    confidence: float = 0.0
    original_text: str = ""
    matched_keywords: List[str] = None
    is_northeast_dialect: bool = False
    
    def __post_init__(self):
        if self.matched_keywords is None:
            self.matched_keywords = []


class NortheastDialectProcessor:
    """
    东北话方言处理器
    识别和处理东北话语音指令
    """
    
    # 东北话唤醒词
    WAKE_WORDS = [
        "大兄弟", "老铁", "哥们儿", "兄弟", "老弟", "老哥",
        "哎我说", "内个", "我说", "哎", "喂",
        "小助手", "助手", "你好", "在吗",
    ]
    
    # 东北话命令映射
    COMMAND_PATTERNS = {
        # 开始监测
        VoiceCommand.START_MONITORING: [
            ["开始", "监测", "检测"],
            ["启动", "监测", "检测"],
            ["打开", "监测", "检测"],
            ["干活", "监测", "检测"],
            ["整", "监测", "检测"],
        ],
        
        # 停止监测
        VoiceCommand.STOP_MONITORING: [
            ["停止", "监测", "检测"],
            ["关闭", "监测", "检测"],
            ["拉倒", "别监测", "别检测"],
            ["消停", "别监测", "别检测"],
            ["拉倒吧", "监测"],
        ],
        
        # 暂停监测
        VoiceCommand.PAUSE_MONITORING: [
            ["暂停", "监测", "检测"],
            ["歇会儿", "监测", "检测"],
            ["休息", "监测", "检测"],
            ["停一会儿", "监测", "检测"],
        ],
        
        # 恢复监测
        VoiceCommand.RESUME_MONITORING: [
            ["恢复", "监测", "检测"],
            ["继续", "监测", "检测"],
            ["接着", "监测", "检测"],
            ["回来", "监测", "检测"],
        ],
        
        # 查询状态
        VoiceCommand.QUERY_STATUS: [
            ["状态", "咋样", "怎么样", "情况"],
            ["咋回事儿", "咋的了", "咋样了"],
            ["现在", "咋样", "情况", "状态"],
            ["给我", "看看", "状态", "咋样"],
        ],
        
        # 查询疲劳
        VoiceCommand.QUERY_FATIGUE: [
            ["疲劳", "累", "困"],
            ["咋样", "疲劳", "累", "困"],
            ["有没有", "疲劳", "累", "困"],
            ["是不是", "疲劳", "累", "困"],
        ],
        
        # 查询呼吸
        VoiceCommand.QUERY_RESPIRATION: [
            ["呼吸", "喘气", "气息"],
            ["咋样", "呼吸", "喘气"],
            ["有没有", "问题", "呼吸", "喘气"],
        ],
        
        # 暂停报警
        VoiceCommand.SNOOZE_ALARM: [
            ["别吵", "别叫", "消停"],
            ["安静", "别喊"],
            ["一会儿", "再叫", "再吵"],
            ["先别", "叫", "吵"],
            ["消停会儿", "别吵", "别叫"],
        ],
        
        # 禁用报警
        VoiceCommand.DISABLE_ALARM: [
            ["关闭", "报警"],
            ["禁用", "报警"],
            ["别", "报警", "响"],
            ["彻底", "别报警"],
        ],
        
        # 启用报警
        VoiceCommand.ENABLE_ALARM: [
            ["打开", "报警"],
            ["启用", "报警"],
            ["开启", "报警"],
        ],
        
        # 提高灵敏度
        VoiceCommand.INCREASE_SENSITIVITY: [
            ["提高", "灵敏度", "敏感"],
            ["增加", "灵敏度", "敏感"],
            ["调高", "灵敏度", "敏感"],
            ["更容易", "检测", "报警"],
            ["更", "敏感", "灵敏"],
        ],
        
        # 降低灵敏度
        VoiceCommand.DECREASE_SENSITIVITY: [
            ["降低", "灵敏度", "敏感"],
            ["减少", "灵敏度", "敏感"],
            ["调低", "灵敏度", "敏感"],
            ["更难", "检测", "报警"],
            ["不", "太", "敏感", "灵敏"],
        ],
        
        # 重置设置
        VoiceCommand.RESET_SETTINGS: [
            ["重置", "设置"],
            ["恢复", "默认", "设置"],
            ["回到", "默认", "设置"],
        ],
        
        # 音量加
        VoiceCommand.VOLUME_UP: [
            ["音量", "大", "高"],
            ["大声", "大点声", "声音大"],
            ["调大", "音量"],
            ["提高", "音量"],
        ],
        
        # 音量减
        VoiceCommand.VOLUME_DOWN: [
            ["音量", "小", "低"],
            ["小声", "小点声", "声音小"],
            ["调小", "音量"],
            ["降低", "音量"],
        ],
        
        # 静音
        VoiceCommand.MUTE: [
            ["静音", "无声", "别出声"],
            ["声音", "关", "关掉"],
        ],
        
        # 取消静音
        VoiceCommand.UNMUTE: [
            ["取消", "静音"],
            ["恢复", "声音"],
            ["打开", "声音"],
        ],
        
        # 确认
        VoiceCommand.CONFIRM: [
            ["对", "是的", "没错"],
            ["行", "可以", "好的"],
            ["中", "整", "来"],
            ["就这么", "定", "整"],
            ["嗯", "啊", "是"],
        ],
        
        # 取消
        VoiceCommand.CANCEL: [
            ["不", "不对", "不是"],
            ["别", "拉倒", "算了"],
            ["取消", "停止"],
            ["拉倒吧", "拉倒"],
        ],
        
        # 帮助
        VoiceCommand.HELP: [
            ["帮助", "帮忙", "咋整"],
            ["怎么", "用", "操作"],
            ["有啥", "功能", "命令"],
            ["告诉我", "怎么", "干啥"],
        ],
    }
    
    # 东北话特征词（用于识别是否是东北话）
    NORTHEAST_FEATURE_WORDS = [
        "咋", "啥", "咋的", "啥的", "咋整", "咋回事",
        "整", "唠", "唠嗑", "扯", "扯犊子",
        "老铁", "哥们儿", "大兄弟", "老弟", "老哥",
        "中", "行", "妥", "妥了",
        "唠", "唠扯", "唠唠",
        "嘎哈", "干啥", "干嘛",
        "稀罕", "稀罕人", "待见",
        "磕碜", "寒碜", "埋汰",
        "得劲", "不得劲", "舒坦",
        "唠嗑", "扯淡", "扯犊子",
        "忽悠", "忽悠人",
        "磨叽", "磨磨唧唧",
        "敞亮", "敞亮人",
        "尿性", "厉害",
        "唠", "唠嗑",
        "消停", "消停点",
        "得瑟", "嘚瑟",
        "造", "造吧",
        "整", "整吧",
        "唠", "唠吧",
    ]
    
    # 标准普通话命令（作为兼容）
    STANDARD_COMMANDS = {
        "开始监测": VoiceCommand.START_MONITORING,
        "停止监测": VoiceCommand.STOP_MONITORING,
        "暂停监测": VoiceCommand.PAUSE_MONITORING,
        "恢复监测": VoiceCommand.RESUME_MONITORING,
        "查询状态": VoiceCommand.QUERY_STATUS,
        "状态": VoiceCommand.QUERY_STATUS,
        "疲劳": VoiceCommand.QUERY_FATIGUE,
        "呼吸": VoiceCommand.QUERY_RESPIRATION,
        "静音": VoiceCommand.MUTE,
        "取消静音": VoiceCommand.UNMUTE,
        "音量加": VoiceCommand.VOLUME_UP,
        "音量减": VoiceCommand.VOLUME_DOWN,
        "停止报警": VoiceCommand.DISABLE_ALARM,
        "打开报警": VoiceCommand.ENABLE_ALARM,
        "帮助": VoiceCommand.HELP,
    }
    
    def __init__(self):
        """
        初始化东北话处理器
        """
        # 编译正则表达式模式（提高匹配速度）
        self._compiled_patterns = {}
        
    def detect_wake_word(self, text: str) -> Tuple[bool, float, List[str]]:
        """
        检测唤醒词
        
        参数:
            text: 输入文本
            
        返回:
            (是否检测到唤醒词, 置信度, 匹配的关键词列表)
        """
        matched_words = []
        total_score = 0.0
        
        text_lower = text.lower()
        
        for wake_word in self.WAKE_WORDS:
            if wake_word in text_lower:
                matched_words.append(wake_word)
                # 根据唤醒词长度和常见程度评分
                score = 0.3 + min(len(wake_word) * 0.05, 0.5)
                total_score = max(total_score, score)
                
        # 额外检测：是否有称呼前缀
        if any(call_word in text_lower for call_word in ["哎", "喂", "我说", "内个"]):
            total_score += 0.1
            
        return len(matched_words) > 0, min(total_score, 1.0), matched_words
    
    def parse_command(self, text: str) -> VoiceCommandResult:
        """
        解析命令
        
        参数:
            text: 输入文本
            
        返回:
            命令结果
        """
        result = VoiceCommandResult(
            original_text=text,
            confidence=0.0
        )
        
        text_lower = text.lower().strip()
        
        if not text_lower:
            return result
            
        # 检测是否是东北话
        northeast_score = self._detect_northeast_dialect(text_lower)
        result.is_northeast_dialect = northeast_score > 0.3
        
        # 首先尝试标准命令匹配
        for cmd_text, cmd in self.STANDARD_COMMANDS.items():
            if cmd_text in text_lower:
                result.command = cmd
                result.confidence = 0.8
                result.matched_keywords = [cmd_text]
                return result
                
        # 然后尝试东北话模式匹配
        best_match = VoiceCommand.UNKNOWN
        best_score = 0.0
        best_keywords = []
        
        for command, pattern_lists in self.COMMAND_PATTERNS.items():
            for pattern_list in pattern_lists:
                # 计算匹配分数
                match_score, matched = self._match_pattern(text_lower, pattern_list)
                
                if match_score > best_score:
                    best_score = match_score
                    best_match = command
                    best_keywords = matched
                    
        # 额外加分：如果有东北话特征
        if northeast_score > 0.3:
            best_score += 0.1
            
        result.command = best_match
        result.confidence = min(best_score, 1.0)
        result.matched_keywords = best_keywords
        
        return result
    
    def _match_pattern(self, text: str, pattern_list: List[str]) -> Tuple[float, List[str]]:
        """
        匹配模式
        
        参数:
            text: 输入文本
            pattern_list: 关键词列表（需要至少匹配部分）
            
        返回:
            (匹配分数, 匹配的关键词列表)
        """
        matched = []
        total_score = 0.0
        
        # 核心关键词是列表的第一个
        if len(pattern_list) > 0:
            core_keyword = pattern_list[0]
            if core_keyword in text:
                matched.append(core_keyword)
                total_score += 0.4  # 核心词权重高
                
                # 检查其他关键词
                for keyword in pattern_list[1:]:
                    if keyword in text:
                        matched.append(keyword)
                        total_score += 0.2  # 其他词权重较低
                        
        return total_score, matched
    
    def _detect_northeast_dialect(self, text: str) -> float:
        """
        检测是否是东北话
        
        返回:
            东北话置信度（0.0-1.0）
        """
        score = 0.0
        matched_words = []
        
        for feature_word in self.NORTHEAST_FEATURE_WORDS:
            if feature_word in text:
                matched_words.append(feature_word)
                # 根据词长和特征性评分
                word_score = 0.05 + min(len(feature_word) * 0.02, 0.1)
                score += word_score
                
        return min(score, 1.0)
    
    def generate_response(self,
                          command: VoiceCommand,
                          is_northeast: bool = True,
                          success: bool = True,
                          extra_info: Dict = None) -> str:
        """
        生成语音反馈（东北话风格）
        
        参数:
            command: 命令类型
            is_northeast: 是否使用东北话
            success: 操作是否成功
            extra_info: 额外信息
            
        返回:
            反馈文本
        """
        extra = extra_info or {}
        
        # 东北话响应模板
        responses_ne = {
            VoiceCommand.UNKNOWN: [
                "没听清你说啥，再说一遍呗？",
                "啥？没太听懂，你再唠唠？",
                "你说啥？我这没太整明白。",
            ],
            
            VoiceCommand.START_MONITORING: [
                "好嘞，这就开始监测，你放心开车！",
                "妥了，监测启动，有情况我立马告诉你。",
                "中，开始干活，有啥事儿招呼我。",
            ],
            
            VoiceCommand.STOP_MONITORING: [
                "行，监测停了，你歇会儿吧。",
                "妥了，不监测了，需要了再叫我。",
                "中，那我先消停会儿。",
            ],
            
            VoiceCommand.PAUSE_MONITORING: [
                "行，先歇会儿，需要了再说。",
                "妥了，暂停一下，一会儿再整。",
                "中，让我也喘口气。",
            ],
            
            VoiceCommand.RESUME_MONITORING: [
                "好嘞，接着监测，你继续开。",
                "妥了，恢复监测，我盯着呢。",
                "中，接着整，有情况告诉你。",
            ],
            
            VoiceCommand.QUERY_STATUS: [
                "现在状态{status}，一切正常，你放心开。",
                "目前状况{status}，没啥事儿，你就稳当开。",
                "现在{status}，都挺好的，别担心。",
            ],
            
            VoiceCommand.QUERY_FATIGUE: [
                "疲劳状态{fatigue_level}，{fatigue_desc}。",
                "目前{fatigue_level}，{fatigue_desc}。",
            ],
            
            VoiceCommand.QUERY_RESPIRATION: [
                "呼吸{resp_status}，{resp_desc}。",
                "呼吸状态{resp_status}，每分钟{resp_rate}次，{resp_desc}。",
            ],
            
            VoiceCommand.SNOOZE_ALARM: [
                "行，我先消停会儿，一会儿再提醒你。",
                "妥了，暂停报警，等会儿再叫你。",
                "中，让耳朵也清静清静。",
            ],
            
            VoiceCommand.DISABLE_ALARM: [
                "行，报警关了，但你可得注意安全啊！",
                "妥了，报警禁用了，但你可别大意。",
                "中，报警停了，安全第一啊！",
            ],
            
            VoiceCommand.ENABLE_ALARM: [
                "好嘞，报警打开了，有情况我立马喊你。",
                "妥了，报警开启，放心开吧。",
                "中，报警整上了，我盯着呢。",
            ],
            
            VoiceCommand.INCREASE_SENSITIVITY: [
                "行，灵敏度调高了，现在更容易检测到疲劳。",
                "妥了，更敏感了，一有情况就告诉你。",
                "中，灵敏度上去了，盯得更紧了。",
            ],
            
            VoiceCommand.DECREASE_SENSITIVITY: [
                "行，灵敏度调低了，不会那么容易响了。",
                "妥了，没那么敏感了，消停多了。",
                "中，灵敏度降了，别太频繁打扰你。",
            ],
            
            VoiceCommand.RESET_SETTINGS: [
                "好嘞，设置都恢复默认了。",
                "妥了，回到出厂设置了。",
                "中，都整回原来那样了。",
            ],
            
            VoiceCommand.VOLUME_UP: [
                "行，声音调大了，听见没？",
                "妥了，大点声，这样清楚。",
                "中，音量上去了。",
            ],
            
            VoiceCommand.VOLUME_DOWN: [
                "行，声音调小了。",
                "妥了，小点声，不吵你。",
                "中，音量降了。",
            ],
            
            VoiceCommand.MUTE: [
                "行，静音了，有情况我用灯闪你。",
                "妥了，不出声了，看灯光提示。",
                "中，静音模式，安全第一。",
            ],
            
            VoiceCommand.UNMUTE: [
                "好嘞，取消静音了。",
                "妥了，有声音了。",
                "中，声音整回来了。",
            ],
            
            VoiceCommand.CONFIRM: [
                "好嘞，就这么整！",
                "妥了，明白！",
                "中，听你的！",
            ],
            
            VoiceCommand.CANCEL: [
                "行，那就拉倒。",
                "妥了，取消了。",
                "中，不整了。",
            ],
            
            VoiceCommand.HELP: [
                "我是东北话语音助手，你可以说："
                "大兄弟，开始监测、停止监测、查询状态、咋回事儿、"
                "别吵、静音、音量大点儿、帮帮我 等等。",
            ],
        }
        
        # 标准普通话响应（备用）
        responses_standard = {
            VoiceCommand.UNKNOWN: "抱歉，我没有听懂，请再说一遍。",
            VoiceCommand.START_MONITORING: "好的，开始监测。",
            VoiceCommand.STOP_MONITORING: "好的，停止监测。",
            VoiceCommand.QUERY_STATUS: "当前状态{status}。",
            VoiceCommand.HELP: "您可以说：开始监测、停止监测、查询状态、音量调节等。",
        }
        
        # 选择响应
        if is_northeast and command in responses_ne:
            response_list = responses_ne[command]
            response_template = random.choice(response_list)
        else:
            response_template = responses_standard.get(command, "好的。")
            
        # 替换模板变量
        response = response_template
        
        # 状态信息
        if '{status}' in response:
            status = extra.get('status', '正常')
            response = response.replace('{status}', status)
            
        if '{fatigue_level}' in response:
            fatigue_level = extra.get('fatigue_level', '正常')
            response = response.replace('{fatigue_level}', fatigue_level)
            
        if '{fatigue_desc}' in response:
            fatigue_desc = extra.get('fatigue_desc', '状态良好')
            response = response.replace('{fatigue_desc}', fatigue_desc)
            
        if '{resp_status}' in response:
            resp_status = extra.get('resp_status', '正常')
            response = response.replace('{resp_status}', resp_status)
            
        if '{resp_rate}' in response:
            resp_rate = extra.get('resp_rate', '16')
            response = response.replace('{resp_rate}', resp_rate)
            
        if '{resp_desc}' in response:
            resp_desc = extra.get('resp_desc', '呼吸平稳')
            response = response.replace('{resp_desc}', resp_desc)
            
        # 失败情况下的响应
        if not success:
            if is_northeast:
                response = f"哎呀，没整明白，出了点问题。{response}"
            else:
                response = f"操作失败。{response}"
                
        return response


class TextToSpeech:
    """
    语音合成模块
    支持东北话风格的语音输出
    """
    
    def __init__(self,
                 use_northeast_accent: bool = True,
                 volume: float = 0.8,
                 rate: int = 150):
        """
        初始化语音合成
        
        参数:
            use_northeast_accent: 是否使用东北话口音（通过调整语速和语调模拟）
            volume: 音量 (0.0-1.0)
            rate: 语速 (单词/分钟)
        """
        self.use_northeast_accent = use_northeast_accent
        self.volume = volume
        self.rate = rate
        
        # 东北话口音调整：稍慢语速，稍低音调
        if use_northeast_accent:
            self.rate = int(rate * 0.9)  # 稍慢
            
        self._engine = None
        self._initialized = False
        
        if PYTTSX3_AVAILABLE:
            try:
                self._engine = pyttsx3.init()
                self._initialized = True
                
                # 设置参数
                self._engine.setProperty('rate', self.rate)
                self._engine.setProperty('volume', self.volume)
                
                # 尝试选择中文语音
                voices = self._engine.getProperty('voices')
                for voice in voices:
                    if 'chinese' in voice.name.lower() or 'zh' in voice.id.lower():
                        self._engine.setProperty('voice', voice.id)
                        break
                        
            except Exception as e:
                print(f"[TTS] pyttsx3 初始化失败: {e}")
                self._initialized = False
                
    def speak(self, text: str, wait: bool = True) -> bool:
        """
        朗读文本
        
        参数:
            text: 要朗读的文本
            wait: 是否等待朗读完成
            
        返回:
            是否成功
        """
        if not text or not text.strip():
            return False
            
        # 东北话特殊处理：某些词的发音提示
        processed_text = self._process_northeast_text(text)
        
        # 尝试使用pyttsx3
        if self._initialized and self._engine:
            try:
                self._engine.say(processed_text)
                if wait:
                    self._engine.runAndWait()
                return True
            except Exception as e:
                print(f"[TTS] 朗读失败: {e}")
                
        # 降级方案：使用winsound播放提示音
        if WINSOUND_AVAILABLE:
            try:
                # 播放简单提示音
                frequency = 800 if '警告' in text or '危险' in text else 500
                duration = 200
                winsound.Beep(frequency, duration)
                return True
            except Exception:
                pass
                
        return False
        
    def _process_northeast_text(self, text: str) -> str:
        """
        处理东北话文本（模拟口音）
        实际上TTS无法真正改变口音，这里只是做一些文本替换
        """
        if not self.use_northeast_accent:
            return text
            
        # 东北话常用词的发音提示（通过插入停顿或调整）
        # 注意：这只是简单的模拟
        replacements = {
            "咋": "怎",
            "啥": "什",
            "整": "做",
            "唠": "聊",
            "扯": "说",
            "中": "行",
            "妥": "好",
            "老铁": "朋友",
            "大兄弟": "兄弟",
        }
        
        processed = text
        for old, new in replacements.items():
            processed = processed.replace(old, new)
            
        return processed
        
    def set_volume(self, volume: float):
        """
        设置音量
        
        参数:
            volume: 音量 (0.0-1.0)
        """
        self.volume = max(0.0, min(1.0, volume))
        if self._initialized and self._engine:
            self._engine.setProperty('volume', self.volume)
            
    def set_rate(self, rate: int):
        """
        设置语速
        
        参数:
            rate: 语速 (单词/分钟)
        """
        self.rate = max(50, min(300, rate))
        if self._initialized and self._engine:
            self._engine.setProperty('rate', self.rate)


class VoiceInteractionManager:
    """
    语音交互管理器
    整合语音识别、方言处理、语音合成
    """
    
    def __init__(self,
                 use_northeast_dialect: bool = True,
                 wake_word_enabled: bool = True,
                 debug_mode: bool = False):
        """
        初始化语音交互管理器
        
        参数:
            use_northeast_dialect: 是否使用东北话模式
            wake_word_enabled: 是否启用唤醒词
            debug_mode: 调试模式（使用文本输入模拟）
        """
        self.use_northeast_dialect = use_northeast_dialect
        self.wake_word_enabled = wake_word_enabled
        self.debug_mode = debug_mode
        
        # 子模块
        self.dialect_processor = NortheastDialectProcessor()
        self.tts = TextToSpeech(use_northeast_accent=use_northeast_dialect)
        
        # 语音识别器
        self._recognizer = None
        self._microphone = None
        
        if SPEECH_RECOGNITION_AVAILABLE and not debug_mode:
            try:
                self._recognizer = sr.Recognizer()
                self._microphone = sr.Microphone()
                
                # 调整环境噪声
                with self._microphone as source:
                    self._recognizer.adjust_for_ambient_noise(source, duration=1)
                    
            except Exception as e:
                print(f"[语音] 麦克风初始化失败: {e}")
                self.debug_mode = True  # 降级到调试模式
                
        # 状态
        self._is_listening = False
        self._is_awake = False
        self._wake_time = 0.0
        self._awake_duration = 30.0  # 唤醒后30秒内有效
        
        # 命令回调
        self._command_callbacks: Dict[VoiceCommand, List[Callable]] = {}
        self._any_command_callbacks: List[Callable] = []
        
        # 历史记录
        self._history: deque = deque(maxlen=50)
        
        # 后台监听线程
        self._listen_thread: Optional[threading.Thread] = None
        self._stop_listen = False
        
        # 音量
        self.volume = 0.8
        self.is_muted = False
        
        # 模拟输入队列（调试模式）
        self._simulated_commands: deque = deque()
        
        print(f"[语音交互] 初始化完成，东北话模式: {use_northeast_dialect}")
        if self.debug_mode:
            print("[语音交互] 调试模式：使用文本输入模拟语音识别")
            
    def on_command(self, command: VoiceCommand, callback: Callable):
        """
        注册命令回调
        
        参数:
            command: 命令类型
            callback: 回调函数，接收 (command, result, extra_info)
        """
        if command not in self._command_callbacks:
            self._command_callbacks[command] = []
        self._command_callbacks[command].append(callback)
        
    def on_any_command(self, callback: Callable):
        """
        注册任意命令回调
        
        参数:
            callback: 回调函数，接收 (command, result)
        """
        self._any_command_callbacks.append(callback)
        
    def start_listening(self):
        """
        开始后台监听
        """
        if self._is_listening:
            return
            
        self._stop_listen = False
        self._is_listening = True
        
        self._listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listen_thread.start()
        
        print("[语音交互] 开始监听")
        
    def stop_listening(self):
        """
        停止监听
        """
        self._stop_listen = True
        self._is_listening = False
        
        if self._listen_thread:
            self._listen_thread.join(timeout=2.0)
            
        print("[语音交互] 停止监听")
        
    def _listen_loop(self):
        """
        后台监听循环
        """
        while not self._stop_listen:
            try:
                if self.debug_mode:
                    # 调试模式：检查模拟输入
                    if self._simulated_commands:
                        text = self._simulated_commands.popleft()
                        self._process_text(text)
                    else:
                        time.sleep(0.1)
                        continue
                        
                # 实际语音识别
                if self._recognizer and self._microphone:
                    with self._microphone as source:
                        # 监听
                        try:
                            audio = self._recognizer.listen(
                                source,
                                timeout=5.0,
                                phrase_time_limit=10.0
                            )
                            
                            # 识别
                            text = self._recognizer.recognize_google(
                                audio,
                                language='zh-CN',
                                show_all=False
                            )
                            
                            if text:
                                self._process_text(text)
                                
                        except sr.WaitTimeoutError:
                            # 超时，继续监听
                            continue
                        except sr.UnknownValueError:
                            # 无法识别
                            continue
                        except sr.RequestError as e:
                            print(f"[语音] 识别服务错误: {e}")
                            time.sleep(5.0)
                            continue
                            
            except Exception as e:
                print(f"[语音] 监听异常: {e}")
                time.sleep(1.0)
                
    def _process_text(self, text: str):
        """
        处理识别到的文本
        
        参数:
            text: 识别到的文本
        """
        if not text or not text.strip():
            return
            
        print(f"[语音] 识别到: {text}")
        
        # 记录历史
        self._history.append({
            'time': time.time(),
            'text': text,
            'type': 'recognized'
        })
        
        # 检查唤醒词
        if self.wake_word_enabled:
            has_wake_word, confidence, matched = self.dialect_processor.detect_wake_word(text)
            
            if has_wake_word:
                print(f"[语音] 检测到唤醒词: {matched}, 置信度: {confidence:.0%}")
                self._is_awake = True
                self._wake_time = time.time()
                
                # 反馈
                if not self.is_muted:
                    responses = [
                        "哎，咋的了大兄弟？",
                        "在呢，有事儿吩咐。",
                        "整啥？",
                    ]
                    response = random.choice(responses) if self.use_northeast_dialect else "我在，请说。"
                    self.speak(response)
                    
                return
                
        # 如果启用了唤醒词但未唤醒，忽略
        if self.wake_word_enabled and not self._is_awake:
            return
            
        # 检查唤醒是否过期
        if self._is_awake:
            elapsed = time.time() - self._wake_time
            if elapsed > self._awake_duration:
                self._is_awake = False
                return
                
        # 解析命令
        result = self.dialect_processor.parse_command(text)
        
        print(f"[语音] 解析结果: {result.command.name}, 置信度: {result.confidence:.0%}")
        
        # 置信度阈值
        if result.confidence < 0.3:
            # 置信度太低，可能是噪音
            return
            
        # 记录
        self._history.append({
            'time': time.time(),
            'text': text,
            'command': result.command.name,
            'confidence': result.confidence,
            'type': 'command'
        })
        
        # 触发回调
        extra_info = {}
        
        # 通用回调
        for callback in self._any_command_callbacks:
            try:
                callback(result.command, result)
            except Exception as e:
                print(f"[语音] 通用回调异常: {e}")
                
        # 特定命令回调
        if result.command in self._command_callbacks:
            for callback in self._command_callbacks[result.command]:
                try:
                    callback_info = callback(result.command, result, extra_info)
                    if callback_info and isinstance(callback_info, dict):
                        extra_info.update(callback_info)
                except Exception as e:
                    print(f"[语音] 命令回调异常: {e}")
                    
        # 生成反馈
        if result.command != VoiceCommand.UNKNOWN:
            response = self.dialect_processor.generate_response(
                command=result.command,
                is_northeast=self.use_northeast_dialect,
                success=True,
                extra_info=extra_info
            )
            
            if response and not self.is_muted:
                self.speak(response)
        else:
            # 未知命令
            if result.confidence > 0.2:
                if self.use_northeast_dialect:
                    self.speak("没听懂，再说一遍呗？")
                else:
                    self.speak("抱歉，我没有听懂。")
                    
    def speak(self, text: str, wait: bool = True) -> bool:
        """
        朗读文本
        
        参数:
            text: 文本
            wait: 是否等待
            
        返回:
            是否成功
        """
        if self.is_muted:
            return False
            
        return self.tts.speak(text, wait)
        
    def simulate_command(self, text: str):
        """
        模拟语音命令（调试模式）
        
        参数:
            text: 命令文本
        """
        if self.debug_mode:
            self._simulated_commands.append(text)
            print(f"[语音] 模拟命令: {text}")
            
    def set_mute(self, muted: bool):
        """
        设置静音
        
        参数:
            muted: 是否静音
        """
        self.is_muted = muted
        if muted:
            print("[语音] 已静音")
        else:
            print("[语音] 取消静音")
            
    def set_volume(self, volume: float):
        """
        设置音量
        
        参数:
            volume: 音量 (0.0-1.0)
        """
        self.volume = max(0.0, min(1.0, volume))
        self.tts.set_volume(self.volume)
        print(f"[语音] 音量: {self.volume:.0%}")
        
    def get_history(self) -> List[Dict]:
        """
        获取历史记录
        
        返回:
            历史记录列表
        """
        return list(self._history)


class NortheastVoiceDemo:
    """
    东北话语音交互演示
    """
    
    @staticmethod
    def run_interactive_demo():
        """
        运行交互式演示
        """
        print("\n" + "=" * 60)
        print("          东北话语音交互系统演示")
        print("=" * 60)
        print("\n可用命令示例（东北话）：")
        print("  唤醒词：大兄弟、老铁、哥们儿、我说")
        print("  命令：")
        print("    - 开始监测 / 启动检测 / 整上")
        print("    - 停止监测 / 别整了 / 拉倒吧")
        print("    - 查询状态 / 咋回事儿 / 咋样了")
        print("    - 别吵 / 消停会儿 / 静音")
        print("    - 音量大点儿 / 小点声")
        print("    - 帮帮我 / 咋整 / 有啥功能")
        print("\n输入 'quit' 退出")
        print("=" * 60)
        
        # 创建管理器
        manager = VoiceInteractionManager(
            use_northeast_dialect=True,
            debug_mode=True  # 使用文本模拟
        )
        
        # 注册回调
        def on_any_cmd(cmd, result):
            print(f"\n[回调] 命令: {cmd.name}")
            print(f"[回调] 原文: {result.original_text}")
            print(f"[回调] 置信度: {result.confidence:.0%}")
            if result.is_northeast_dialect:
                print("[回调] 检测到东北话口音！")
                
        manager.on_any_command(on_any_cmd)
        
        # 开始模拟监听
        manager.start_listening()
        
        try:
            while True:
                user_input = input("\n请输入命令 (或 'quit' 退出): ").strip()
                
                if user_input.lower() == 'quit':
                    break
                    
                if user_input:
                    manager.simulate_command(user_input)
                    time.sleep(0.5)  # 等待处理
                    
        except KeyboardInterrupt:
            print("\n\n用户中断")
        finally:
            manager.stop_listening()
            print("\n演示结束")


if __name__ == "__main__":
    NortheastVoiceDemo.run_interactive_demo()
