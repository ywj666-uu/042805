import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import os
import json
import numpy as np


class LSTMClassifier(nn.Module):
    """
    基于LSTM的时序疲劳分类器
    """
    
    def __init__(self,
                 input_size: int = 16,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 num_classes: int = 4,
                 dropout: float = 0.3,
                 bidirectional: bool = False):
        """
        初始化LSTM分类器
        
        参数:
            input_size: 输入特征维度
            hidden_size: 隐藏层大小
            num_layers: LSTM层数
            num_classes: 分类类别数
            dropout: Dropout比例
            bidirectional: 是否使用双向LSTM
        """
        super(LSTMClassifier, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        
        # 方向乘数（双向则为2）
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * self.num_directions, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        """
        初始化权重
        """
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)
                
    def forward(self,
                x: torch.Tensor,
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple]:
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, sequence_length, input_size)
            hidden: 隐藏状态 (h0, c0)
            
        返回:
            (输出概率, 隐藏状态)
        """
        batch_size = x.size(0)
        
        # 初始化隐藏状态（如果未提供）
        if hidden is None:
            h0 = torch.zeros(
                self.num_layers * self.num_directions,
                batch_size,
                self.hidden_size,
                device=x.device
            )
            c0 = torch.zeros(
                self.num_layers * self.num_directions,
                batch_size,
                self.hidden_size,
                device=x.device
            )
            hidden = (h0, c0)
            
        # LSTM前向
        lstm_out, hidden = self.lstm(x, hidden)
        
        # 取最后一个时间步的输出
        if self.bidirectional:
            # 双向：拼接前向和后向的最后输出
            forward_out = lstm_out[:, -1, :self.hidden_size]
            backward_out = lstm_out[:, 0, self.hidden_size:]
            last_out = torch.cat([forward_out, backward_out], dim=1)
        else:
            # 单向：取最后一个时间步
            last_out = lstm_out[:, -1, :]
            
        # 全连接层
        logits = self.fc_layers(last_out)
        
        return logits, hidden
    
    def predict(self,
                x: torch.Tensor,
                return_probs: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        预测（推理模式）
        
        参数:
            x: 输入张量
            return_probs: 是否返回概率
            
        返回:
            (预测类别, 概率分布)
        """
        self.eval()
        
        with torch.no_grad():
            logits, _ = self.forward(x)
            
            if return_probs:
                probs = F.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                return predictions, probs
            else:
                predictions = torch.argmax(logits, dim=1)
                return predictions, None
                
    def get_config(self) -> Dict:
        """
        获取模型配置
        
        返回:
            配置字典
        """
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'num_classes': self.num_classes,
            'bidirectional': self.bidirectional,
            'model_type': 'LSTMClassifier'
        }


class GRUClassifier(nn.Module):
    """
    基于GRU的时序疲劳分类器
    比LSTM更轻量，参数更少
    """
    
    def __init__(self,
                 input_size: int = 16,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 num_classes: int = 4,
                 dropout: float = 0.3,
                 bidirectional: bool = False):
        """
        初始化GRU分类器
        
        参数同LSTMClassifier
        """
        super(GRUClassifier, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        
        self.num_directions = 2 if bidirectional else 1
        
        # GRU层
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * self.num_directions, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        """
        初始化权重
        """
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)
                
    def forward(self,
                x: torch.Tensor,
                hidden: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        """
        batch_size = x.size(0)
        
        if hidden is None:
            hidden = torch.zeros(
                self.num_layers * self.num_directions,
                batch_size,
                self.hidden_size,
                device=x.device
            )
            
        gru_out, hidden = self.gru(x, hidden)
        
        if self.bidirectional:
            forward_out = gru_out[:, -1, :self.hidden_size]
            backward_out = gru_out[:, 0, self.hidden_size:]
            last_out = torch.cat([forward_out, backward_out], dim=1)
        else:
            last_out = gru_out[:, -1, :]
            
        logits = self.fc_layers(last_out)
        
        return logits, hidden
    
    def predict(self,
                x: torch.Tensor,
                return_probs: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        预测
        """
        self.eval()
        
        with torch.no_grad():
            logits, _ = self.forward(x)
            
            if return_probs:
                probs = F.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                return predictions, probs
            else:
                predictions = torch.argmax(logits, dim=1)
                return predictions, None
                
    def get_config(self) -> Dict:
        """
        获取模型配置
        """
        config = super().get_config() if hasattr(super(), 'get_config') else {}
        config.update({
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'num_classes': self.num_classes,
            'bidirectional': self.bidirectional,
            'model_type': 'GRUClassifier'
        })
        return config


class AttentionLayer(nn.Module):
    """
    注意力机制层
    用于增强LSTM/GRU的时序建模能力
    """
    
    def __init__(self, hidden_size: int, attention_size: int = 64):
        """
        初始化注意力层
        
        参数:
            hidden_size: 隐藏层大小
            attention_size: 注意力层大小
        """
        super(AttentionLayer, self).__init__()
        
        self.attention_weights = nn.Sequential(
            nn.Linear(hidden_size, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1, bias=False)
        )
        
    def forward(self, lstm_outputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            lstm_outputs: LSTM输出 (batch_size, sequence_length, hidden_size)
            
        返回:
            (加权输出, 注意力权重)
        """
        # 计算注意力得分
        # (batch_size, sequence_length, 1)
        attention_scores = self.attention_weights(lstm_outputs)
        
        # 应用Softmax得到注意力权重
        # (batch_size, sequence_length, 1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # 加权求和
        # (batch_size, hidden_size)
        weighted_output = torch.sum(attention_weights * lstm_outputs, dim=1)
        
        return weighted_output, attention_weights.squeeze(-1)


class LSTMAttentionClassifier(nn.Module):
    """
    带注意力机制的LSTM分类器
    """
    
    def __init__(self,
                 input_size: int = 16,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 num_classes: int = 4,
                 dropout: float = 0.3,
                 attention_size: int = 64):
        """
        初始化带注意力的LSTM分类器
        """
        super(LSTMAttentionClassifier, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )
        
        # 注意力层
        self.attention = AttentionLayer(hidden_size, attention_size)
        
        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        """
        初始化权重
        """
        for name, param in self.named_parameters():
            if 'lstm' in name:
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    nn.init.constant_(param.data, 0)
                    
    def forward(self,
                x: torch.Tensor,
                hidden: Optional[Tuple] = None) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        前向传播
        
        返回:
            (logits, hidden, {'attention_weights': ...})
        """
        batch_size = x.size(0)
        
        if hidden is None:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            hidden = (h0, c0)
            
        # LSTM前向
        lstm_out, hidden = self.lstm(x, hidden)
        
        # 注意力机制
        attention_output, attention_weights = self.attention(lstm_out)
        
        # 全连接层
        logits = self.fc_layers(attention_output)
        
        return logits, hidden, {'attention_weights': attention_weights}
    
    def predict(self,
                x: torch.Tensor,
                return_probs: bool = True,
                return_attention: bool = False) -> Tuple:
        """
        预测
        """
        self.eval()
        
        with torch.no_grad():
            logits, _, aux = self.forward(x)
            predictions = torch.argmax(logits, dim=1)
            
            results = [predictions]
            
            if return_probs:
                probs = F.softmax(logits, dim=1)
                results.append(probs)
                
            if return_attention:
                results.append(aux.get('attention_weights'))
                
            return tuple(results)
            
    def get_config(self) -> Dict:
        """
        获取模型配置
        """
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'num_classes': self.num_classes,
            'model_type': 'LSTMAttentionClassifier'
        }


class ModelManager:
    """
    模型管理器
    用于保存、加载、管理多个模型
    """
    
    # 可用模型类型
    MODEL_TYPES = {
        'LSTMClassifier': LSTMClassifier,
        'GRUClassifier': GRUClassifier,
        'LSTMAttentionClassifier': LSTMAttentionClassifier,
        'BiLSTMClassifier': LSTMClassifier  # 复用LSTMClassifier，但bidirectional=True
    }
    
    def __init__(self,
                 model_dir: str = 'models',
                 device: str = None):
        """
        初始化模型管理器
        
        参数:
            model_dir: 模型保存目录
            device: 计算设备
        """
        self.model_dir = model_dir
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建模型目录
        os.makedirs(model_dir, exist_ok=True)
        
        # 当前加载的模型
        self.current_model = None
        self.current_model_name = None
        
    def create_model(self,
                     model_type: str,
                     **kwargs) -> nn.Module:
        """
        创建新模型
        
        参数:
            model_type: 模型类型
            **kwargs: 模型参数
            
        返回:
            创建的模型
        """
        if model_type == 'BiLSTMClassifier':
            # 双向LSTM
            kwargs['bidirectional'] = True
            model_class = LSTMClassifier
        elif model_type in self.MODEL_TYPES:
            model_class = self.MODEL_TYPES[model_type]
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
            
        model = model_class(**kwargs)
        model = model.to(self.device)
        
        return model
    
    def save_model(self,
                   model: nn.Module,
                   model_name: str,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional = None,
                   epoch: int = 0,
                   metrics: Dict = None,
                   normalization_stats: Dict = None):
        """
        保存模型
        
        参数:
            model: 模型
            model_name: 模型名称
            optimizer: 优化器（可选）
            scheduler: 学习率调度器（可选）
            epoch: 当前epoch
            metrics: 评估指标
            normalization_stats: 归一化统计量
        """
        model_path = os.path.join(self.model_dir, f"{model_name}.pth")
        config_path = os.path.join(self.model_dir, f"{model_name}_config.json")
        
        # 准备保存的内容
        save_dict = {
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'metrics': metrics or {},
            'normalization_stats': normalization_stats
        }
        
        if optimizer is not None:
            save_dict['optimizer_state_dict'] = optimizer.state_dict()
            
        if scheduler is not None:
            save_dict['scheduler_state_dict'] = scheduler.state_dict()
            
        # 获取模型配置
        if hasattr(model, 'get_config'):
            config = model.get_config()
        else:
            config = {}
            
        # 保存模型权重
        torch.save(save_dict, model_path)
        
        # 保存配置
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
            
        print(f"模型已保存到: {model_path}")
        print(f"配置已保存到: {config_path}")
        
    def load_model(self,
                   model_name: str,
                   model_type: str = None,
                   **kwargs) -> Tuple[nn.Module, Dict]:
        """
        加载模型
        
        参数:
            model_name: 模型名称
            model_type: 模型类型（可选，优先从配置文件读取）
            **kwargs: 额外参数
            
        返回:
            (模型, 额外信息字典)
        """
        model_path = os.path.join(self.model_dir, f"{model_name}.pth")
        config_path = os.path.join(self.model_dir, f"{model_name}_config.json")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
            
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 尝试加载配置
        config = {}
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                
        # 确定模型类型
        if model_type is None:
            model_type = config.get('model_type', 'LSTMClassifier')
            
        # 创建模型
        model_config = config.copy()
        model_config.pop('model_type', None)
        model_config.update(kwargs)  # 允许覆盖参数
        
        model = self.create_model(model_type, **model_config)
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        # 准备额外信息
        extra_info = {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {}),
            'normalization_stats': checkpoint.get('normalization_stats'),
            'config': config
        }
        
        # 缓存当前模型
        self.current_model = model
        self.current_model_name = model_name
        
        print(f"模型已从 {model_path} 加载")
        print(f"模型类型: {model_type}")
        
        return model, extra_info
    
    def get_available_models(self) -> List[str]:
        """
        获取可用的模型列表
        
        返回:
            模型名称列表
        """
        if not os.path.exists(self.model_dir):
            return []
            
        models = []
        for filename in os.listdir(self.model_dir):
            if filename.endswith('.pth') and not filename.endswith('_config.pth'):
                model_name = filename[:-4]  # 去掉.pth
                models.append(model_name)
                
        return models
    
    def predict(self,
                x: torch.Tensor,
                model_name: str = None,
                **kwargs) -> Tuple:
        """
        使用加载的模型进行预测
        
        参数:
            x: 输入张量
            model_name: 模型名称（可选，使用当前加载的模型）
            **kwargs: 传递给predict的参数
            
        返回:
            预测结果
        """
        if model_name is not None and model_name != self.current_model_name:
            self.load_model(model_name)
            
        if self.current_model is None:
            raise RuntimeError("没有加载的模型，请先调用load_model")
            
        # 确保x在正确的设备上
        x = x.to(self.device)
        
        return self.current_model.predict(x, **kwargs)


# 疲劳状态标签
FATIGUE_LABELS = {
    0: 'Normal',
    1: 'Low Fatigue',
    2: 'Medium Fatigue',
    3: 'High Fatigue'
}

FATIGUE_COLORS = {
    0: (0, 255, 0),      # 绿色
    1: (0, 255, 255),    # 青色
    2: (0, 165, 255),    # 橙色
    3: (0, 0, 255)       # 红色
}


def get_label_info(label: int) -> Dict:
    """
    获取标签信息
    
    参数:
        label: 标签索引
        
    返回:
        包含名称和颜色的字典
    """
    return {
        'label': FATIGUE_LABELS.get(label, 'Unknown'),
        'color': FATIGUE_COLORS.get(label, (255, 255, 255))
    }
