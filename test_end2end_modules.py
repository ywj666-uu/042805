"""
端到端像素级检测架构 - 测试脚本
用于验证各模块是否能正常工作
"""

import sys
import os
import numpy as np
import torch

print("=" * 60)
print("端到端像素级检测架构 - 模块测试")
print("=" * 60)

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

# ==========================================================================
# 测试1: 导入所有模块
# ==========================================================================
print("\n[测试1] 导入模块...")
try:
    from src.end_to_end_detector import UnifiedFaceDetector, MTCNNDetector
    from src.roi_extractor import ROIExtractor
    from src.cnn_lstm_model import CNNLSTMNetwork, create_default_roi_config
    from src.end_to_end_data_loader import (
        EndToEndDataset,
        create_synthetic_end2end_dataset,
        split_end2end_dataset,
        create_end2end_dataloaders
    )
    print("  ✓ 所有模块导入成功")
except Exception as e:
    print(f"  ✗ 模块导入失败: {e}")
    sys.exit(1)

# ==========================================================================
# 测试2: 测试ROI配置和模型创建
# ==========================================================================
print("\n[测试2] 测试模型创建...")

try:
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  设备: {device}")
    
    # 创建ROI配置
    roi_configs = create_default_roi_config(
        input_channels=1,
        eye_size=(64, 64),
        mouth_size=(96, 64)
    )
    print(f"  ROI配置: {list(roi_configs.keys())}")
    
    # 创建模型
    model = CNNLSTMNetwork(
        roi_configs=roi_configs,
        cnn_latent_dim=128,
        cnn_fusion_dim=256,
        lstm_hidden_size=128,
        lstm_num_layers=1,
        lstm_dropout=0.1,
        num_classes=4,
        share_cnn_weights=True,
        bidirectional_lstm=False
    )
    model = model.to(device)
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print("  ✓ 模型创建成功")
except Exception as e:
    print(f"  ✗ 模型创建失败: {e}")
    import traceback
    traceback.print_exc()

# ==========================================================================
# 测试3: 测试合成数据创建和加载
# ==========================================================================
print("\n[测试3] 测试数据加载器...")

try:
    # 创建合成数据集
    print("  创建合成数据集...")
    sequences, labels = create_synthetic_end2end_dataset(
        num_sequences=100,
        sequence_length=30,
        roi_types=['left_eye', 'right_eye', 'mouth'],
        input_channels=1
    )
    
    print(f"  序列数量: {len(sequences)}")
    print(f"  标签分布: {np.bincount(labels)}")
    
    # 检查单个序列的形状
    first_seq = sequences[0]
    for roi_type, roi_data in first_seq.items():
        print(f"  {roi_type} 形状: {roi_data.shape}")
    
    # 划分数据集
    print("  划分数据集...")
    split_data = split_end2end_dataset(
        sequences=sequences,
        labels=labels,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
        stratified=True
    )
    
    print(f"  训练集: {len(split_data['train_sequences'])} 序列")
    print(f"  验证集: {len(split_data['val_sequences'])} 序列")
    print(f"  测试集: {len(split_data['test_sequences'])} 序列")
    
    # 创建DataLoader
    print("  创建DataLoader...")
    dataloaders = create_end2end_dataloaders(
        split_data=split_data,
        batch_size=4,
        num_workers=0
    )
    
    train_loader = dataloaders['train']
    
    # 获取一个批次
    print("  获取一个批次...")
    batch = next(iter(train_loader))
    roi_tensors, batch_labels = batch
    
    for roi_type, tensor in roi_tensors.items():
        print(f"  {roi_type} 批次形状: {tensor.shape}")
    print(f"  标签批次形状: {batch_labels.shape}")
    
    print("  ✓ 数据加载器测试成功")
except Exception as e:
    print(f"  ✗ 数据加载器测试失败: {e}")
    import traceback
    traceback.print_exc()

# ==========================================================================
# 测试4: 测试模型前向传播
# ==========================================================================
print("\n[测试4] 测试模型前向传播...")

try:
    # 准备输入
    roi_tensors_gpu = {}
    for roi_type, tensor in roi_tensors.items():
        roi_tensors_gpu[roi_type] = tensor.to(device)
        
    # 测试forward_sequence（训练模式）
    print("  测试 forward_sequence (训练模式)...")
    logits, hidden = model.forward_sequence(roi_tensors_gpu)
    print(f"  logits 形状: {logits.shape}")
    
    # 计算softmax
    probs = torch.softmax(logits, dim=1)
    predictions = torch.argmax(logits, dim=1)
    print(f"  预测结果: {predictions.cpu().numpy()}")
    print(f"  真实标签: {batch_labels.numpy()}")
    
    # 测试forward_step（推理模式）
    print("  测试 forward_step (推理模式)...")
    
    # 取第一帧
    single_frame_rois = {}
    for roi_type, tensor in roi_tensors.items():
        # (batch, seq, c, h, w) -> (batch, c, h, w) for first frame
        single_frame_rois[roi_type] = tensor[:, 0].to(device)
        
    logits_step, hidden_step = model.forward_step(single_frame_rois, hidden=None)
    print(f"  单步logits形状: {logits_step.shape}")
    
    print("  ✓ 模型前向传播测试成功")
except Exception as e:
    print(f"  ✗ 模型前向传播测试失败: {e}")
    import traceback
    traceback.print_exc()

# ==========================================================================
# 测试5: 测试ROI提取器
# ==========================================================================
print("\n[测试5] 测试ROI提取器...")

try:
    # 创建ROI提取器
    roi_extractor = ROIExtractor(
        eye_size=(64, 64),
        mouth_size=(96, 64),
        grayscale=True,
        normalize=True
    )
    print("  ROI提取器创建成功")
    print(f"  眼睛尺寸: {roi_extractor.eye_size}")
    print(f"  嘴部尺寸: {roi_extractor.mouth_size}")
    print(f"  灰度模式: {roi_extractor.grayscale}")
    
    # 创建模拟检测结果
    dummy_detection = {
        'box': np.array([100, 100, 300, 400]),
        'keypoints': np.array([
            [120, 180],  # 左眼
            [280, 180],  # 右眼
            [200, 250],  # 鼻子
            [200, 320],  # 嘴巴中心
            [150, 350],  # 左嘴角
            [250, 350],  # 右嘴角
        ]),
        'confidence': 0.95
    }
    
    # 创建模拟图像
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # 测试提取所有ROI
    rois = roi_extractor.extract_all(dummy_image, dummy_detection, 
                                       ['left_eye', 'right_eye', 'mouth'])
    
    for roi_type, roi in rois.items():
        print(f"  {roi_type} ROI 形状: {roi.shape}")
        
    print("  ✓ ROI提取器测试成功")
except Exception as e:
    print(f"  ✗ ROI提取器测试失败: {e}")
    import traceback
    traceback.print_exc()

# ==========================================================================
# 测试6: 测试训练循环
# ==========================================================================
print("\n[测试6] 测试简单训练循环...")

try:
    import torch.optim as optim
    import torch.nn as nn
    
    # 创建损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # 简单训练步骤
    model.train()
    
    roi_tensors_gpu = {}
    for roi_type, tensor in roi_tensors.items():
        roi_tensors_gpu[roi_type] = tensor.to(device)
    batch_labels_gpu = batch_labels.to(device)
    
    # 前向传播
    optimizer.zero_grad()
    logits, _ = model.forward_sequence(roi_tensors_gpu)
    loss = criterion(logits, batch_labels_gpu)
    
    # 反向传播
    loss.backward()
    optimizer.step()
    
    print(f"  训练损失: {loss.item():.4f}")
    print("  ✓ 训练循环测试成功")
except Exception as e:
    print(f"  ✗ 训练循环测试失败: {e}")
    import traceback
    traceback.print_exc()

# ==========================================================================
# 总结
# ==========================================================================
print("\n" + "=" * 60)
print("模块测试完成！")
print("=" * 60)
print("""
端到端像素级检测架构已实现以下模块：

1. 人脸检测器 (src/end_to_end_detector.py)
   - UnifiedFaceDetector: 统一接口
   - MTCNNDetector: MTCNN检测器（5点关键点）
   - YOLOv8FaceDetector: YOLOv8人脸检测器

2. ROI提取器 (src/roi_extractor.py)
   - ROIExtractor: 提取眼部、嘴部、面部ROI
   - 支持灰度和彩色
   - 自动归一化

3. CNN-LSTM模型 (src/cnn_lstm_model.py)
   - MultiBranchCNN: 多分支CNN（支持权重共享）
   - CNNLSTMNetwork: CNN-LSTM混合网络
   - forward_sequence: 训练模式
   - forward_step: 推理模式

4. 数据加载器 (src/end_to_end_data_loader.py)
   - EndToEndDataset: 数据集封装
   - VideoToROIExtractor: 从视频提取ROI序列
   - create_synthetic_end2end_dataset: 创建合成数据

5. 训练脚本 (train_end2end.py)
   - 支持合成数据测试
   - 支持视频预处理
   - 支持训练和验证
   - 早停机制、学习率调度

6. 推理主程序 (main_end2end.py)
   - 实时视频处理
   - 序列缓冲和推理
   - 结果可视化
   - 报警系统集成

使用方法：
- 测试模式: python train_end2end.py --use_synthetic --model_name test_model
- 预处理视频: python train_end2end.py --preprocess_videos path/to/videos
- 运行推理: python main_end2end.py --model_name test_model
""")
