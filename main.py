# 驾驶员疲劳监测系统
# Driver Fatigue Monitoring System

import sys
import os

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from config import Config
from src.main import FatigueMonitor


def print_banner():
    """
    打印启动横幅
    """
    banner = """
╔══════════════════════════════════════════════════════════════╗
║           驾驶员疲劳监测系统                                    ║
║       Driver Fatigue Monitoring System                         ║
╠══════════════════════════════════════════════════════════════╣
║  功能模块:                                                      ║
║  ✅ 人脸关键点检测 (MediaPipe Face Mesh)                      ║
║  ✅ 眼睛闭合度检测 & PERCLOS计算                              ║
║  ✅ 哈欠频率识别                                                ║
║  ✅ 头部姿态估计                                                ║
║  ✅ 特征提取 & 疲劳分类                                         ║
║  ✅ 多级报警机制                                                ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_instructions():
    """
    打印操作说明
    """
    instructions = """
操作说明:
  ┌─────────────────────────────────────────┐
  │  按键         功能                       │
  ├─────────────────────────────────────────┤
  │   q          退出程序                    │
  │   r          重置监测状态                │
  │  ESC         退出程序                    │
  └─────────────────────────────────────────┘

疲劳状态说明:
  - Normal (绿色):       正常状态
  - Low Fatigue (青色):  轻度疲劳
  - Medium Fatigue (橙色): 中度疲劳
  - High Fatigue (红色): 重度疲劳

报警级别说明:
  - Level 1: 轻度警告 (1000Hz, 间隔响)
  - Level 2: 中度警告 (1500Hz, 快速间隔响)
  - Level 3: 重度警告 (2000Hz, 持续响)
    """
    print(instructions)


def main():
    """
    主函数
    """
    # 打印横幅
    print_banner()
    
    # 检查依赖
    print("正在检查依赖...")
    try:
        import cv2
        import mediapipe
        import numpy
        import torch
        print("✅ 所有核心依赖已安装")
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请运行: pip install -r requirements.txt")
        sys.exit(1)
    
    # 打印操作说明
    print_instructions()
    
    # 创建配置
    config = Config()
    
    # 询问用户是否需要调整配置
    print("\n" + "=" * 60)
    print("配置确认:")
    print(f"  - 视频源: 摄像头 (#{config.VIDEO_SOURCE})")
    print(f"  - 分辨率: {config.FRAME_WIDTH}x{config.FRAME_HEIGHT}")
    print(f"  - EAR阈值: {config.EYE_AR_THRESHOLD}")
    print(f"  - PERCLOS阈值: {config.PERCLOS_THRESHOLD * 100}%")
    print(f"  - 哈欠频率阈值: {config.YAWN_FREQUENCY_THRESHOLD}次/分钟")
    print("=" * 60)
    
    # 等待用户确认
    input("\n按回车键开始监测...")
    
    # 创建并运行监测器
    try:
        monitor = FatigueMonitor(config)
        print("\n[系统] 正在启动摄像头...")
        print("[系统] 监测已开始，请注视摄像头\n")
        monitor.run()
    except KeyboardInterrupt:
        print("\n[系统] 用户中断")
    except Exception as e:
        print(f"\n[错误] 发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n[系统] 程序已退出")


if __name__ == "__main__":
    main()
