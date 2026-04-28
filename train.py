import os
import sys
import argparse
import time
from datetime import datetime
from typing import Dict, Optional
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.lstm_classifier import (
    LSTMClassifier, 
    GRUClassifier, 
    LSTMAttentionClassifier,
    ModelManager,
    FATIGUE_LABELS
)
from src.data_loader import (
    NTHUDDDLoader,
    CustomDataset,
    split_dataset,
    create_dataloaders,
    SyntheticDataGenerator
)
from src.temporal_feature_extractor import FeatureStatistics


class Trainer:
    """
    模型训练器
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 test_loader: Optional[DataLoader] = None,
                 device: str = None,
                 config: Dict = None):
        """
        初始化训练器
        
        参数:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            device: 计算设备
            config: 训练配置
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model = self.model.to(self.device)
        
        # 配置
        self.config = config or {}
        self.lr = self.config.get('learning_rate', 1e-3)
        self.weight_decay = self.config.get('weight_decay', 1e-5)
        self.class_weights = self.config.get('class_weights', None)
        
        # 损失函数和优化器
        self.criterion = self._create_criterion()
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.start_epoch = 0
        
        print(f"训练器初始化完成")
        print(f"设备: {self.device}")
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
    def _create_criterion(self) -> nn.Module:
        """
        创建损失函数
        """
        if self.class_weights is not None:
            weight = torch.tensor(self.class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weight)
        else:
            criterion = nn.CrossEntropyLoss()
            
        return criterion
    
    def _create_optimizer(self) -> optim.Optimizer:
        """
        创建优化器
        """
        optimizer_type = self.config.get('optimizer', 'adam')
        
        if optimizer_type.lower() == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay
            )
        elif optimizer_type.lower() == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay
            )
        elif optimizer_type.lower() == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.lr,
                momentum=0.9,
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器: {optimizer_type}")
            
        return optimizer
    
    def _create_scheduler(self) -> Optional:
        """
        创建学习率调度器
        """
        scheduler_type = self.config.get('scheduler', 'plateau')
        
        if scheduler_type is None:
            return None
            
        if scheduler_type == 'plateau':
            scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                verbose=True
            )
        elif scheduler_type == 'step':
            step_size = self.config.get('scheduler_step_size', 20)
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=step_size,
                gamma=0.5
            )
        else:
            scheduler = None
            
        return scheduler
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        训练一个epoch
        
        返回:
            (平均损失, 准确率)
        """
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        for batch_idx, (sequences, labels) in enumerate(self.train_loader):
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            # 支持不同模型的forward返回
            outputs = self.model(sequences)
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
                
            # 计算损失
            loss = self.criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            self.optimizer.step()
            
            # 记录
            total_loss += loss.item()
            
            # 预测
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 进度
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}], "
                      f"Loss: {avg_loss:.4f}")
                
        # 计算指标
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return avg_loss, accuracy
    
    def validate(self, loader: DataLoader, phase: str = 'val') -> Tuple[float, float, Dict]:
        """
        验证/测试
        
        参数:
            loader: 数据加载器
            phase: 阶段 ('val' 或 'test')
            
        返回:
            (平均损失, 准确率, 详细指标)
        """
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for sequences, labels in loader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                outputs = self.model(sequences)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                    
                # 计算损失
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # 预测
                probs = torch.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
        # 计算指标
        avg_loss = total_loss / len(loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        # 详细指标
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_predictions, average=None, zero_division=0
        )
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'f1': f1.tolist(),
            'support': support.tolist(),
            'macro_precision': np.mean(precision),
            'macro_recall': np.mean(recall),
            'macro_f1': np.mean(f1),
            'confusion_matrix': cm.tolist()
        }
        
        return avg_loss, accuracy, metrics
    
    def train(self,
              num_epochs: int = 50,
              save_dir: str = 'models',
              model_name: str = 'fatigue_lstm',
              early_stopping_patience: int = 10,
              normalization_stats: Dict = None) -> Dict:
        """
        完整训练流程
        
        参数:
            num_epochs: 训练轮数
            save_dir: 保存目录
            model_name: 模型名称
            early_stopping_patience: 早停耐心值
            normalization_stats: 归一化统计量
            
        返回:
            训练历史
        """
        print("\n" + "=" * 60)
        print(f"开始训练，共 {num_epochs} 个epoch")
        print("=" * 60)
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 早停相关
        patience_counter = 0
        best_epoch = 0
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch, num_epochs):
            epoch_start_time = time.time()
            
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print("-" * 40)
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc, val_metrics = self.validate(self.val_loader, 'val')
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # 当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            
            # 打印信息
            epoch_time = time.time() - epoch_start_time
            print(f"\n训练结果:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.4f}")
            print(f"  Learning Rate: {current_lr:.2e}")
            print(f"  Epoch Time: {epoch_time:.1f}s")
            
            # 保存最佳模型
            if val_acc > self.best_val_acc:
                print(f"  验证准确率从 {self.best_val_acc:.4f} 提升到 {val_acc:.4f}，保存模型...")
                
                self.best_val_acc = val_acc
                self.best_model_state = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'val_metrics': val_metrics
                }
                best_epoch = epoch
                patience_counter = 0
                
                # 保存检查点
                checkpoint_path = os.path.join(save_dir, f"{model_name}_best.pth")
                torch.save(self.best_model_state, checkpoint_path)
            else:
                patience_counter += 1
                print(f"  验证准确率未提升，耐心值: {patience_counter}/{early_stopping_patience}")
                
            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()
                    
            # 早停检查
            if patience_counter >= early_stopping_patience:
                print(f"\n早停触发，在 epoch {epoch + 1} 停止训练")
                break
                
        total_time = time.time() - start_time
        print(f"\n" + "=" * 60)
        print(f"训练完成！总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
        print(f"最佳验证准确率: {self.best_val_acc:.4f} (epoch {best_epoch + 1})")
        
        # 加载最佳模型进行最终测试
        if self.test_loader is not None and self.best_model_state is not None:
            print("\n使用最佳模型进行测试...")
            self.model.load_state_dict(self.best_model_state['model_state_dict'])
            
            test_loss, test_acc, test_metrics = self.validate(self.test_loader, 'test')
            
            print(f"测试结果:")
            print(f"  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
            print(f"  Macro Precision: {test_metrics['macro_precision']:.4f}")
            print(f"  Macro Recall: {test_metrics['macro_recall']:.4f}")
            print(f"  Macro F1: {test_metrics['macro_f1']:.4f}")
            
            # 保存完整模型
            model_manager = ModelManager(model_dir=save_dir, device=self.device)
            
            # 准备保存的指标
            final_metrics = {
                'best_epoch': best_epoch,
                'val_accuracy': self.best_val_acc,
                'test_accuracy': test_acc,
                'test_metrics': test_metrics,
                'training_history': self.history
            }
            
            # 保存模型（包含配置和统计量）
            if hasattr(self.model, 'get_config'):
                model_config = self.model.get_config()
            else:
                model_config = {}
                
            # 保存为标准格式
            model_manager.save_model(
                model=self.model,
                model_name=model_name,
                optimizer=self.optimizer,
                epoch=best_epoch,
                metrics=final_metrics,
                normalization_stats=normalization_stats
            )
            
            # 保存训练历史
            history_path = os.path.join(save_dir, f"{model_name}_history.json")
            with open(history_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2)
                
            # 绘制训练曲线
            self._plot_training_history(save_dir, model_name)
            
            # 保存混淆矩阵图
            self._plot_confusion_matrix(
                test_metrics['confusion_matrix'],
                save_dir,
                f"{model_name}_confusion_matrix"
            )
            
        print("=" * 60)
        
        return self.history
    
    def _plot_training_history(self, save_dir: str, model_name: str):
        """
        绘制训练历史曲线
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 损失曲线
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training & Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 准确率曲线
        axes[1].plot(self.history['train_acc'], label='Train Acc')
        axes[1].plot(self.history['val_acc'], label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training & Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = os.path.join(save_dir, f"{model_name}_training_curves.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"训练曲线已保存到: {plot_path}")
        
    def _plot_confusion_matrix(self,
                                cm: list,
                                save_dir: str,
                                filename: str,
                                class_names: list = None):
        """
        绘制混淆矩阵
        """
        if class_names is None:
            class_names = [FATIGUE_LABELS.get(i, str(i)) for i in range(len(cm))]
            
        cm_array = np.array(cm)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制热力图
        im = ax.imshow(cm_array, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        # 设置标签
        ax.set(xticks=np.arange(cm_array.shape[1]),
               yticks=np.arange(cm_array.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names,
               title='Confusion Matrix',
               ylabel='True Label',
               xlabel='Predicted Label')
        
        # 旋转标签
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                 rotation_mode="anchor")
        
        # 添加数值
        thresh = cm_array.max() / 2.
        for i in range(cm_array.shape[0]):
            for j in range(cm_array.shape[1]):
                ax.text(j, i, format(cm_array[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm_array[i, j] > thresh else "black")
                
        plt.tight_layout()
        
        plot_path = os.path.join(save_dir, f"{filename}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"混淆矩阵已保存到: {plot_path}")


def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='疲劳检测LSTM模型训练')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='data',
                        help='数据目录')
    parser.add_argument('--use_synthetic', action='store_true',
                        help='使用合成数据（用于测试）')
    parser.add_argument('--sequence_length', type=int, default=60,
                        help='序列长度')
    parser.add_argument('--feature_dim', type=int, default=16,
                        help='特征维度')
    parser.add_argument('--step_size', type=int, default=30,
                        help='滑动窗口步长')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='LSTMClassifier',
                        choices=['LSTMClassifier', 'GRUClassifier', 
                                 'LSTMAttentionClassifier', 'BiLSTMClassifier'],
                        help='模型类型')
    parser.add_argument('--hidden_size', type=int, default=128,
                        help='隐藏层大小')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='RNN层数')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout比例')
    parser.add_argument('--num_classes', type=int, default=4,
                        help='类别数')
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='权重衰减')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'adamw', 'sgd'],
                        help='优化器')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                        help='早停耐心值')
    parser.add_argument('--use_class_weights', action='store_true',
                        help='使用类别权重（处理类别不平衡）')
    
    # 数据划分
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='测试集比例')
    
    # 保存参数
    parser.add_argument('--save_dir', type=str, default='models',
                        help='模型保存目录')
    parser.add_argument('--model_name', type=str, default=None,
                        help='模型名称（默认自动生成）')
    
    # 其他
    parser.add_argument('--device', type=str, default=None,
                        help='计算设备（cpu/cuda）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--no_augmentation', action='store_true',
                        help='禁用数据增强')
    parser.add_argument('--no_normalize', action='store_true',
                        help='禁用特征归一化')
    
    return parser.parse_args()


def set_seed(seed: int):
    """
    设置随机种子
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    """
    主函数
    """
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 确定设备
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
        
    print("=" * 60)
    print("疲劳检测LSTM模型训练")
    print("=" * 60)
    print(f"设备: {device}")
    print(f"模型类型: {args.model_type}")
    print(f"使用合成数据: {args.use_synthetic}")
    print()
    
    # 生成模型名称（如果未提供）
    if args.model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.model_name = f"fatigue_{args.model_type.lower()}_{timestamp}"
        
    print(f"模型名称: {args.model_name}")
    
    # 加载数据
    print("\n正在加载数据...")
    
    if args.use_synthetic:
        # 使用合成数据
        print("使用合成数据进行训练...")
        generator = SyntheticDataGenerator(
            sequence_length=args.sequence_length,
            feature_dim=args.feature_dim,
            n_samples_per_class=200  # 每个类别200个样本
        )
        sequences, labels = generator.generate()
    else:
        # 从数据目录加载
        if not os.path.exists(args.data_dir):
            print(f"警告: 数据目录 {args.data_dir} 不存在")
            print("将使用合成数据进行演示...")
            generator = SyntheticDataGenerator(
                sequence_length=args.sequence_length,
                feature_dim=args.feature_dim,
                n_samples_per_class=200
            )
            sequences, labels = generator.generate()
        else:
            # 尝试加载NTHU-DDD格式
            loader = NTHUDDDLoader(
                data_dir=args.data_dir,
                sequence_length=args.sequence_length,
                feature_dim=args.feature_dim,
                step_size=args.step_size
            )
            sequences, labels = loader.load()
            
    if len(sequences) == 0:
        print("错误: 未加载到任何数据")
        sys.exit(1)
        
    print(f"数据加载完成: {len(sequences)} 个序列")
    
    # 划分数据集
    print("\n正在划分数据集...")
    split_data = split_dataset(
        sequences=sequences,
        labels=labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        stratified=True
    )
    
    # 创建DataLoader
    print("\n正在创建DataLoader...")
    loader_info = create_dataloaders(
        split_data=split_data,
        batch_size=args.batch_size,
        normalize=not args.no_normalize,
        use_augmentation=not args.no_augmentation,
        num_workers=0
    )
    
    train_loader = loader_info['train']
    val_loader = loader_info['val']
    test_loader = loader_info['test']
    normalization_stats = loader_info.get('normalization_stats')
    
    print(f"训练集批次: {len(train_loader)}")
    print(f"验证集批次: {len(val_loader)}")
    print(f"测试集批次: {len(test_loader)}")
    
    # 计算类别权重（如果需要）
    class_weights = None
    if args.use_class_weights:
        print("\n计算类别权重...")
        from collections import Counter
        train_labels = split_data['train'][1]
        label_counts = Counter(train_labels)
        total = len(train_labels)
        
        class_weights = []
        for i in range(args.num_classes):
            count = label_counts.get(i, 0)
            if count == 0:
                weight = 1.0
            else:
                weight = total / (args.num_classes * count)
            class_weights.append(weight)
            
        print(f"类别权重: {class_weights}")
        
    # 创建模型
    print("\n正在创建模型...")
    
    # 处理双向LSTM
    is_bidirectional = args.model_type == 'BiLSTMClassifier'
    model_class = args.model_type
    if model_class == 'BiLSTMClassifier':
        model_class = 'LSTMClassifier'
        
    model_config = {
        'input_size': args.feature_dim,
        'hidden_size': args.hidden_size,
        'num_layers': args.num_layers,
        'num_classes': args.num_classes,
        'dropout': args.dropout
    }
    
    if is_bidirectional:
        model_config['bidirectional'] = True
        
    # 根据模型类型创建
    if model_class == 'LSTMClassifier':
        model = LSTMClassifier(**model_config)
    elif model_class == 'GRUClassifier':
        model = GRUClassifier(**model_config)
    elif model_class == 'LSTMAttentionClassifier':
        model = LSTMAttentionClassifier(**model_config)
    else:
        raise ValueError(f"不支持的模型类型: {args.model_type}")
        
    print(f"模型结构:")
    print(model)
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建训练器
    trainer_config = {
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'optimizer': args.optimizer,
        'class_weights': class_weights,
        'scheduler': 'plateau'
    }
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=trainer_config
    )
    
    # 开始训练
    history = trainer.train(
        num_epochs=args.num_epochs,
        save_dir=args.save_dir,
        model_name=args.model_name,
        early_stopping_patience=args.early_stopping_patience,
        normalization_stats=normalization_stats
    )
    
    print("\n训练完成！")
    print(f"模型保存在: {os.path.abspath(args.save_dir)}")


if __name__ == "__main__":
    main()
