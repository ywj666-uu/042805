"""
端到端像素级检测架构 - 实时推理主程序
从原始像素到疲劳状态的端到端推理
"""

import cv2
import numpy as np
import torch
import time
import sys
import os
from typing import Dict, Optional, List, Tuple
from collections import deque
import argparse

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.end_to_end_detector import UnifiedFaceDetector, get_primary_face
from src.roi_extractor import ROIExtractor, visualize_rois
from src.cnn_lstm_model import CNNLSTMNetwork, ModelManager, create_default_roi_config
from src.alarm_system import AlarmSystem, VisualAlarmIndicator


class EndToEndInferenceEngine:
    """
    端到端推理引擎
    实时处理视频帧，使用CNN-LSTM模型进行疲劳检测
    """
    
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
    
    def __init__(self,
                 model_name: str,
                 model_dir: str = 'models',
                 sequence_length: int = 60,
                 inference_interval: int = 10,
                 device: str = None,
                 roi_types: List[str] = None):
        """
        初始化推理引擎
        
        参数:
            model_name: 模型名称
            model_dir: 模型目录
            sequence_length: 序列长度
            inference_interval: 推理间隔（每N帧推理一次）
            device: 计算设备
            roi_types: ROI类型列表
        """
        self.model_name = model_name
        self.model_dir = model_dir
        self.sequence_length = sequence_length
        self.inference_interval = inference_interval
        
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.roi_types = roi_types or ['left_eye', 'right_eye', 'mouth']
        
        print(f"[端到端推理引擎] 初始化...")
        print(f"[端到端推理引擎] 设备: {self.device}")
        print(f"[端到端推理引擎] 序列长度: {sequence_length}")
        print(f"[端到端推理引擎] 推理间隔: 每 {inference_interval} 帧")
        
        # 加载模型
        self.model_manager = ModelManager(model_dir=model_dir, device=self.device)
        self.model, self.model_info = self.model_manager.load_model(model_name)
        self.model.eval()
        
        # 获取ROI配置
        self.roi_configs = self.model_info.get('config', {}).get('roi_configs', {})
        
        # 初始化人脸检测器
        print("[端到端推理引擎] 初始化人脸检测器...")
        self.face_detector = UnifiedFaceDetector(device=self.device)
        
        # 初始化ROI提取器
        print("[端到端推理引擎] 初始化ROI提取器...")
        
        # 从模型配置推断ROI参数
        input_channels = 1  # 默认灰度
        for roi_type, config in self.roi_configs.items():
            if 'input_channels' in config:
                input_channels = config['input_channels']
                break
                
        grayscale = (input_channels == 1)
        
        self.roi_extractor = ROIExtractor(
            grayscale=grayscale,
            normalize=True
        )
        
        # ROI序列缓冲区
        # 存储每帧的ROI张量
        self.roi_buffer = {roi_type: deque(maxlen=sequence_length) for roi_type in self.roi_types}
        
        # 帧计数
        self.frame_count = 0
        self.inference_count = 0
        
        # 推理结果缓存
        self.current_prediction = 0
        self.current_probabilities = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.last_prediction = 0
        self.prediction_smoothing = 0.7  # 平滑因子
        
        # LSTM隐藏状态
        self.hidden_state = None
        
        # 报警系统
        self.alarm_system = AlarmSystem(enable_sound=True)
        self.visual_indicator = VisualAlarmIndicator()
        
        # 性能统计
        self.inference_times = deque(maxlen=100)
        self.fps = 0.0
        self.start_time = None
        
        print("[端到端推理引擎] 初始化完成！")
        
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        处理单帧
        
        参数:
            frame: 输入图像 (BGR)
            
        返回:
            (可视化图像, 状态信息)
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 检测人脸
        detections = self.face_detector.detect(frame)
        
        if detections is None or len(detections) == 0:
            # 没有检测到人脸
            display_frame = self._draw_no_face_warning(display_frame)
            self._reset_buffer()
            
            return display_frame, {
                'face_detected': False,
                'prediction': self.current_prediction,
                'probabilities': self.current_probabilities,
                'alarm_level': 0
            }
            
        # 获取主要人脸
        primary_face = get_primary_face(detections)
        
        # 提取ROI
        rois = self.roi_extractor.extract_all(frame, primary_face, self.roi_types)
        
        # 转换为张量并添加到缓冲区
        roi_tensors = {}
        for roi_type in self.roi_types:
            if roi_type in rois:
                roi = rois[roi_type]
                # 转换为CHW格式
                if len(roi.shape) == 3:
                    roi_chw = np.transpose(roi, (2, 0, 1))
                else:
                    roi_chw = np.expand_dims(roi, axis=0)
                    
                self.roi_buffer[roi_type].append(roi_chw.astype(np.float32))
            else:
                # 缺失的ROI，用零填充
                zero_roi = self._create_zero_roi(roi_type)
                self.roi_buffer[roi_type].append(zero_roi)
                
        # 绘制检测结果
        display_frame = self.face_detector.draw_detections(display_frame, detections)
        
        # 可视化ROI（可选）
        # display_frame = visualize_rois(display_frame, rois, primary_face, 
        #                                grayscale=self.roi_extractor.grayscale)
        
        # 检查是否有足够的帧进行推理
        has_enough_frames = all(
            len(buffer) >= self.sequence_length 
            for buffer in self.roi_buffer.values()
        )
        
        # 定期推理
        if has_enough_frames and self.frame_count % self.inference_interval == 0:
            self._run_inference()
            
        # 更新帧计数
        self.frame_count += 1
        
        # 报警系统
        alarm_level = self._get_alarm_level(self.current_prediction)
        _, _ = self.alarm_system.update_alarm_level(alarm_level)
        
        # 绘制结果
        display_frame = self._draw_results(
            display_frame,
            prediction=self.current_prediction,
            probabilities=self.current_probabilities,
            alarm_level=alarm_level,
            has_enough_frames=has_enough_frames
        )
        
        # 计算FPS
        if self.start_time is None:
            self.start_time = time.time()
        else:
            elapsed = time.time() - self.start_time
            if elapsed > 1:
                self.fps = self.frame_count / elapsed
                
        cv2.putText(display_frame, f"FPS: {self.fps:.1f}",
                   (w - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                   
        # 状态信息
        state_info = {
            'face_detected': True,
            'prediction': self.current_prediction,
            'probabilities': self.current_probabilities.tolist(),
            'alarm_level': alarm_level,
            'label': self.FATIGUE_LABELS[self.current_prediction],
            'frame_count': self.frame_count,
            'inference_count': self.inference_count,
            'buffer_ready': has_enough_frames
        }
        
        return display_frame, state_info
    
    def _run_inference(self):
        """
        运行推理
        """
        inference_start = time.time()
        
        # 准备输入张量
        sequence_tensors = {}
        
        for roi_type in self.roi_types:
            # 获取最近的sequence_length帧
            buffer_list = list(self.roi_buffer[roi_type])[-self.sequence_length:]
            
            # 转换为numpy数组 (sequence_length, C, H, W)
            sequence_array = np.stack(buffer_list, axis=0)
            
            # 转换为张量 (1, sequence_length, C, H, W)
            sequence_tensor = torch.from_numpy(sequence_array).float().unsqueeze(0)
            sequence_tensor = sequence_tensor.to(self.device)
            
            sequence_tensors[roi_type] = sequence_tensor
            
        # 运行模型
        with torch.no_grad():
            logits, self.hidden_state = self.model.forward_sequence(sequence_tensors)
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1)
            
        # 更新预测（带平滑）
        new_probs = probabilities[0].cpu().numpy()
        
        # 指数移动平均平滑
        self.current_probabilities = (
            self.prediction_smoothing * self.current_probabilities +
            (1 - self.prediction_smoothing) * new_probs
        )
        
        self.current_prediction = int(np.argmax(self.current_probabilities))
        
        # 记录推理时间
        inference_time = time.time() - inference_start
        self.inference_times.append(inference_time)
        self.inference_count += 1
        
    def _create_zero_roi(self, roi_type: str) -> np.ndarray:
        """
        创建零填充的ROI
        """
        # 获取ROI尺寸
        if roi_type in ['left_eye', 'right_eye']:
            h, w = self.roi_extractor.eye_size
        elif roi_type == 'mouth':
            h, w = self.roi_extractor.mouth_size
        else:
            h, w = 64, 64
            
        channels = 1 if self.roi_extractor.grayscale else 3
        
        return np.zeros((channels, h, w), dtype=np.float32)
    
    def _reset_buffer(self):
        """
        重置ROI缓冲区
        """
        for roi_type in self.roi_types:
            self.roi_buffer[roi_type].clear()
            
    def _get_alarm_level(self, prediction: int) -> int:
        """
        根据预测获取报警级别
        """
        # 直接使用预测作为报警级别
        return prediction
    
    def _draw_results(self,
                      frame: np.ndarray,
                      prediction: int,
                      probabilities: np.ndarray,
                      alarm_level: int,
                      has_enough_frames: bool) -> np.ndarray:
        """
        绘制检测结果
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 获取标签和颜色
        label = self.FATIGUE_LABELS[prediction]
        color = self.FATIGUE_COLORS[prediction]
        confidence = probabilities[prediction]
        
        # 绘制状态标签
        y_pos = 30
        line_height = 30
        
        # 标题
        cv2.putText(display_frame, "=== End-to-End Detection ===",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += line_height
        
        # 缓冲区状态
        buffer_status = "Buffer Ready" if has_enough_frames else f"Buffer Filling..."
        cv2.putText(display_frame, f"Status: {buffer_status}",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y_pos += line_height
        
        if has_enough_frames:
            # 预测结果
            cv2.putText(display_frame, f"State: {label}",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y_pos += line_height
            
            # 置信度
            cv2.putText(display_frame, f"Confidence: {confidence:.2%}",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            y_pos += line_height
            
            # 概率分布
            cv2.putText(display_frame, "Probabilities:",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_pos += 20
            
            for i, (lbl, prob) in enumerate(zip(self.FATIGUE_LABELS.values(), probabilities)):
                bar_width = int(prob * 150)
                bar_color = self.FATIGUE_COLORS[i]
                
                # 绘制条形图
                cv2.rectangle(display_frame,
                             (10, y_pos), (10 + bar_width, y_pos + 15),
                             bar_color, -1)
                cv2.rectangle(display_frame,
                             (10, y_pos), (160, y_pos + 15),
                             (255, 255, 255), 1)
                
                # 标签
                cv2.putText(display_frame, f"{lbl[:2]}: {prob:.0%}",
                           (170, y_pos + 12),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                           
                y_pos += 20
                
            # 报警状态
            y_pos += 10
            alarm_text = f"Alarm Level: {alarm_level}"
            if alarm_level > 0:
                alarm_text += f" - {self.FATIGUE_LABELS[alarm_level]}"
                
            cv2.putText(display_frame, alarm_text,
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                       self.FATIGUE_COLORS[alarm_level], 2)
        else:
            # 缓冲区填充中
            buffer_size = min(len(b) for b in self.roi_buffer.values())
            progress = buffer_size / self.sequence_length
            
            # 进度条
            bar_width = int(progress * 200)
            cv2.rectangle(display_frame,
                         (10, y_pos), (10 + bar_width, y_pos + 20),
                         (0, 255, 255), -1)
            cv2.rectangle(display_frame,
                         (10, y_pos), (210, y_pos + 20),
                         (255, 255, 255), 1)
                         
            cv2.putText(display_frame, f"Collecting frames: {buffer_size}/{self.sequence_length}",
                       (10, y_pos + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                       
        # 右上角状态指示器
        indicator_size = 50
        indicator_x = w - indicator_size - 20
        indicator_y = 50
        
        if has_enough_frames:
            # 闪烁效果
            indicator_color = self.visual_indicator.get_color(alarm_level)
        else:
            indicator_color = (128, 128, 128)  # 灰色
            
        cv2.rectangle(display_frame,
                     (indicator_x, indicator_y),
                     (indicator_x + indicator_size, indicator_y + indicator_size),
                     indicator_color, -1)
        cv2.rectangle(display_frame,
                     (indicator_x, indicator_y),
                     (indicator_x + indicator_size, indicator_y + indicator_size),
                     (255, 255, 255), 2)
                     
        # 平均推理时间
        if self.inference_times:
            avg_inference = np.mean(self.inference_times) * 1000
            cv2.putText(display_frame, f"Inference: {avg_inference:.1f}ms",
                       (w - 180, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                       
        return display_frame
    
    def _draw_no_face_warning(self, frame: np.ndarray) -> np.ndarray:
        """
        绘制未检测到人脸的警告
        """
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # 半透明遮罩
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.2, display_frame, 0.8, 0, display_frame)
        
        # 警告文本
        text = "No Face Detected!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.5
        thickness = 3
        
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (h + text_size[1]) // 2
        
        cv2.putText(display_frame, text, (text_x, text_y),
                   font, font_scale, (0, 0, 255), thickness)
                   
        return display_frame
    
    def reset(self):
        """
        重置状态
        """
        self._reset_buffer()
        self.frame_count = 0
        self.inference_count = 0
        self.current_prediction = 0
        self.current_probabilities = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.hidden_state = None
        self.alarm_system.stop_alarm()
        self.inference_times.clear()
        self.start_time = None
        
    def stop(self):
        """
        停止
        """
        self.alarm_system.stop_alarm()


def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='端到端疲劳检测实时推理')
    
    parser.add_argument('--model_name', type=str, required=True,
                       help='模型名称（不包含_end2end.pth后缀）')
    parser.add_argument('--model_dir', type=str, default='models',
                       help='模型目录')
    parser.add_argument('--sequence_length', type=int, default=60,
                       help='序列长度')
    parser.add_argument('--inference_interval', type=int, default=10,
                       help='推理间隔（每N帧推理一次）')
    parser.add_argument('--device', type=str, default=None,
                       help='计算设备（cpu/cuda）')
    parser.add_argument('--source', type=int, default=0,
                       help='视频源（默认0为摄像头）')
    parser.add_argument('--no_sound', action='store_true',
                       help='禁用声音报警')
    
    return parser.parse_args()


def main():
    """
    主函数
    """
    args = parse_args()
    
    # 打印横幅
    banner = """
╔══════════════════════════════════════════════════════════════╗
║      端到端疲劳检测系统 (像素级检测)                         ║
║  End-to-End Fatigue Detection (Pixel-Level)                  ║
╠══════════════════════════════════════════════════════════════╣
║  架构: 原始像素 → CNN-LSTM → 疲劳状态                        ║
║  特点: 自动学习眼部、嘴部的纹理和时序特征                    ║
║        无需硬编码EAR、PERCLOS等特征                          ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)
    
    # 创建推理引擎
    try:
        engine = EndToEndInferenceEngine(
            model_name=args.model_name,
            model_dir=args.model_dir,
            sequence_length=args.sequence_length,
            inference_interval=args.inference_interval,
            device=args.device
        )
    except Exception as e:
        print(f"错误: 无法创建推理引擎: {e}")
        print("\n提示: 请确保模型已训练并保存在指定目录")
        print("可以使用以下命令训练模型:")
        print("  python train_end2end.py --use_synthetic --model_name test_model")
        return
    
    # 禁用声音（如果需要）
    if args.no_sound:
        engine.alarm_system.enable_sound = False
        
    # 打开视频源
    print(f"\n正在打开视频源: {args.source}")
    cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print(f"错误: 无法打开视频源 {args.source}")
        return
        
    print("视频源已打开")
    print("\n操作说明:")
    print("  - 按 'q' 键退出")
    print("  - 按 'r' 键重置状态")
    print("\n开始实时检测...\n")
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("无法读取视频帧")
                break
                
            # 处理帧
            processed_frame, state_info = engine.process_frame(frame)
            
            # 显示
            cv2.imshow('End-to-End Fatigue Detection', processed_frame)
            
            # 处理键盘输入
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n正在退出...")
                break
            elif key == ord('r'):
                print("状态已重置")
                engine.reset()
                
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        # 清理
        cap.release()
        engine.stop()
        cv2.destroyAllWindows()
        print("\n程序已退出")


if __name__ == "__main__":
    main()
