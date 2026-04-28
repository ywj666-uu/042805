"""
端到端像素级检测架构 - 训练脚本
从原始像素到疲劳状态的端到端训练
"""

import os
import sys
import argparse
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.cnn_lstm_model import CNNLSTMNetwork, ModelManager, create_default_roi_config
from src.end_to_end_data_loader import (
    EndToEndDataset,
    VideoToROIExtractor,
    DatasetPreprocessor,
    load_end2end_dataset,
    split_end2end_dataset,
    create_end2end_dataloaders,
    create_synthetic_end2end_dataset
)
from src.end_to_end_detector import UnifiedFaceDetector
from src.roi_extractor import ROIExtractor


class EndToEndTrainer:
    """
    端到端训练器
    """
    
    def __init__(self,
                 model: CNNLSTMNetwork,
                 train_loader,
                 val_loader,
                 test_loader = None,
                 device: str = None,
                 config: Dict = None):
        """
        初始化训练器
        
        参数:
            model: CNN-LSTM模型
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
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model = self.model.to(self.device)
        
        # 配置
        self.config = config or {}
        self.lr = self.config.get('learning_rate', 1e-4)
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
        
        print(f"[端到端训练器] 初始化完成")
        print(f"[端到端训练器] 设备: {self.device}")
        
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
        
        for batch_idx, (roi_tensors, labels) in enumerate(self.train_loader):
            # 将ROI张量移动到设备
            for roi_type in roi_tensors:
                roi_tensors[roi_type] = roi_tensors[roi_type].to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            logits, _ = self.model.forward_sequence(roi_tensors)
            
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
            if (batch_idx + 1) % 5 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}], "
                      f"Loss: {avg_loss:.4f}")
                
        # 计算指标
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return avg_loss, accuracy
    
    def validate(self, loader, phase: str = 'val') -> Tuple[float, float, Dict]:
        """
        验证/测试
        
        参数:
            loader: 数据加载器
            phase: 阶段
            
        返回:
            (平均损失, 准确率, 详细指标)
        """
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for roi_tensors, labels in loader:
                # 移动到设备
                for roi_type in roi_tensors:
                    roi_tensors[roi_type] = roi_tensors[roi_type].to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                logits, _ = self.model.forward_sequence(roi_tensors)
                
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
            'macro_precision': float(np.mean(precision)),
            'macro_recall': float(np.mean(recall)),
            'macro_f1': float(np.mean(f1)),
            'confusion_matrix': cm.tolist()
        }
        
        return avg_loss, accuracy, metrics
    
    def train(self,
              num_epochs: int = 50,
              save_dir: str = 'models',
              model_name: str = 'fatigue_end2end',
              early_stopping_patience: int = 10) -> Dict:
        """
        完整训练流程
        
        参数:
            num_epochs: 训练轮数
            save_dir: 保存目录
            model_name: 模型名称
            early_stopping_patience: 早停耐心值
            
        返回:
            训练历史
        """
        print("\n" + "=" * 60)
        print(f"端到端训练开始，共 {num_epochs} 个epoch")
        print("=" * 60)
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 早停相关
        patience_counter = 0
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print("-" * 40)
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc, val_metrics = self.validate(self.val_loader, 'val')
            
            # 记录历史
            self.history['train_loss'].append(float(train_loss))
            self.history['train_acc'].append(float(train_acc))
            self.history['val_loss'].append(float(val_loss))
            self.history['val_acc'].append(float(val_acc))
            
            # 当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(float(current_lr))
            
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
                patience_counter = 0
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
        print(f"最佳验证准确率: {self.best_val_acc:.4f}")
        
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
            
            # 保存模型
            model_manager = ModelManager(model_dir=save_dir, device=self.device)
            
            final_metrics = {
                'best_epoch': self.best_model_state['epoch'],
                'val_accuracy': self.best_val_acc,
                'test_accuracy': test_acc,
                'test_metrics': test_metrics,
                'training_history': self.history
            }
            
            model_manager.save_model(
                model=self.model,
                model_name=model_name,
                optimizer=self.optimizer,
                epoch=self.best_model_state['epoch'],
                metrics=final_metrics
            )
            
            # 保存训练历史
            history_path = os.path.join(save_dir, f"{model_name}_end2end_history.json")
            import json
            with open(history_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2)
                
            # 绘制训练曲线
            self._plot_training_history(save_dir, model_name)
            
            # 混淆矩阵
            self._plot_confusion_matrix(
                test_metrics['confusion_matrix'],
                save_dir,
                f"{model_name}_end2end_confusion"
            )
            
        print("=" * 60)
        
        return self.history
    
    def _plot_training_history(self, save_dir: str, model_name: str):
        """
        绘制训练历史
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
        
        plot_path = os.path.join(save_dir, f"{model_name}_end2end_curves.png")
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
            class_names = ['Normal', 'Low', 'Medium', 'High']
            
        cm_array = np.array(cm)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        im = ax.imshow(cm_array, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        ax.set(xticks=np.arange(cm_array.shape[1]),
               yticks=np.arange(cm_array.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names,
               title='Confusion Matrix (End-to-End)',
               ylabel='True Label',
               xlabel='Predicted Label')
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                 rotation_mode="anchor")
        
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
    parser = argparse.ArgumentParser(description='端到端疲劳检测模型训练')
    
    # 数据模式
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument('--use_synthetic', action='store_true',
                           help='使用合成数据（用于测试）')
    data_group.add_argument('--data_path', type=str, default=None,
                           help='数据集路径（.pkl文件或包含视频的目录）')
    data_group.add_argument('--preprocess_videos', type=str, default=None,
                           help='视频目录路径（用于预处理提取ROI）')
    
    # 预处理参数
    parser.add_argument('--preprocess_output', type=str, default='data/end2end',
                       help='预处理输出目录')
    parser.add_argument('--sequence_length', type=int, default=60,
                       help='序列长度')
    parser.add_argument('--step_size', type=int, default=30,
                       help='滑动窗口步长')
    parser.add_argument('--frame_interval', type=int, default=1,
                       help='帧间隔（降采样）')
    
    # ROI参数
    parser.add_argument('--grayscale', action='store_true', default=True,
                       help='使用灰度图')
    parser.add_argument('--eye_size', type=int, nargs=2, default=[64, 64],
                       help='眼睛ROI尺寸 (height width)')
    parser.add_argument('--mouth_size', type=int, nargs=2, default=[96, 64],
                       help='嘴部ROI尺寸 (height width)')
    
    # 模型参数
    parser.add_argument('--cnn_latent_dim', type=int, default=256,
                       help='CNN潜在维度')
    parser.add_argument('--cnn_fusion_dim', type=int, default=512,
                       help='CNN融合维度')
    parser.add_argument('--lstm_hidden_size', type=int, default=256,
                       help='LSTM隐藏层大小')
    parser.add_argument('--lstm_num_layers', type=int, default=2,
                       help='LSTM层数')
    parser.add_argument('--lstm_dropout', type=float, default=0.2,
                       help='LSTM Dropout')
    parser.add_argument('--num_classes', type=int, default=4,
                       help='分类类别数')
    parser.add_argument('--share_cnn_weights', action='store_true', default=True,
                       help='共享CNN权重（双眼）')
    parser.add_argument('--bidirectional_lstm', action='store_true',
                       help='使用双向LSTM')
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='权重衰减')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'adamw', 'sgd'],
                       help='优化器')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                       help='早停耐心值')
    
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
    parser.add_argument('--model_name', type=str, default='fatigue_end2end',
                       help='模型名称')
    
    # 其他
    parser.add_argument('--device', type=str, default=None,
                       help='计算设备')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='数据加载器工作进程数')
    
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
    print("端到端疲劳检测模型训练")
    print("=" * 60)
    print(f"设备: {device}")
    
    # ========== 模式1: 预处理视频 ==========
    if args.preprocess_videos:
        print(f"\n[模式] 预处理视频: {args.preprocess_videos}")
        
        # 创建检测器和ROI提取器
        print("初始化人脸检测器...")
        face_detector = UnifiedFaceDetector(device=device)
        
        input_channels = 1 if args.grayscale else 3
        
        print("初始化ROI提取器...")
        roi_extractor = ROIExtractor(
            eye_size=tuple(args.eye_size),
            mouth_size=tuple(args.mouth_size),
            grayscale=args.grayscale,
            normalize=True
        )
        
        # 创建预处理器
        preprocessor = DatasetPreprocessor(
            face_detector=face_detector,
            roi_extractor=roi_extractor,
            sequence_length=args.sequence_length,
            step_size=args.step_size
        )
        
        # 处理视频
        stats = preprocessor.process_directory(
            data_dir=args.preprocess_videos,
            output_dir=args.preprocess_output
        )
        
        print(f"\n预处理完成！")
        print(f"输出目录: {args.preprocess_output}")
        
        return
    
    # ========== 加载数据 ==========
    print("\n[数据加载]")
    
    if args.use_synthetic:
        print("使用合成数据...")
        
        input_channels = 1 if args.grayscale else 3
        roi_types = ['left_eye', 'right_eye', 'mouth']
        
        sequences, labels = create_synthetic_end2end_dataset(
            num_sequences=200,
            sequence_length=args.sequence_length,
            roi_types=roi_types,
            input_channels=input_channels
        )
        
        metadata = {
            'roi_types': roi_types,
            'sequence_length': args.sequence_length
        }
    else:
        print(f"加载数据集: {args.data_path}")
        sequences, labels, metadata = load_end2end_dataset(args.data_path)
        
    # ========== 划分数据集 ==========
    print("\n[数据集划分]")
    split_data = split_end2end_dataset(
        sequences=sequences,
        labels=labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        stratified=True
    )
    
    # ========== 创建DataLoader ==========
    print("\n[创建DataLoader]")
    dataloaders = create_end2end_dataloaders(
        split_data=split_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    train_loader = dataloaders['train']
    val_loader = dataloaders['val']
    test_loader = dataloaders['test']
    
    # ========== 创建模型 ==========
    print("\n[创建模型]")
    
    # 构建ROI配置
    roi_types = metadata.get('roi_types', ['left_eye', 'right_eye', 'mouth'])
    input_channels = 1 if args.grayscale else 3
    
    roi_configs = {}
    for roi_type in roi_types:
        if roi_type in ['left_eye', 'right_eye']:
            roi_configs[roi_type] = {
                'input_channels': input_channels,
                'input_size': tuple(args.eye_size)
            }
        elif roi_type == 'mouth':
            roi_configs[roi_type] = {
                'input_channels': input_channels,
                'input_size': tuple(args.mouth_size)
            }
        else:
            roi_configs[roi_type] = {
                'input_channels': input_channels,
                'input_size': (64, 64)
            }
            
    print(f"ROI配置: {roi_configs}")
    
    # 创建模型
    model = CNNLSTMNetwork(
        roi_configs=roi_configs,
        cnn_latent_dim=args.cnn_latent_dim,
        cnn_fusion_dim=args.cnn_fusion_dim,
        lstm_hidden_size=args.lstm_hidden_size,
        lstm_num_layers=args.lstm_num_layers,
        lstm_dropout=args.lstm_dropout,
        num_classes=args.num_classes,
        share_cnn_weights=args.share_cnn_weights,
        bidirectional_lstm=args.bidirectional_lstm
    )
    
    model = model.to(device)
    
    # 打印模型信息
    print(f"\n模型结构:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # ========== 创建训练器 ==========
    trainer_config = {
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'optimizer': args.optimizer,
        'scheduler': 'plateau'
    }
    
    trainer = EndToEndTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=trainer_config
    )
    
    # ========== 开始训练 ==========
    history = trainer.train(
        num_epochs=args.num_epochs,
        save_dir=args.save_dir,
        model_name=args.model_name,
        early_stopping_patience=args.early_stopping_patience
    )
    
    print("\n训练完成！")


if __name__ == "__main__":
    main()
