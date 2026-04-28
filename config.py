class Config:
    # 视频捕获设置
    VIDEO_SOURCE = 0  # 0表示默认摄像头
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 30
    
    # 人脸检测设置
    FACE_DETECTION_CONFIDENCE = 0.5
    FACE_LANDMARKS_CONFIDENCE = 0.5
    
    # 人脸检测器后端选择
    # 可选: 'mediapipe' (默认, 468点, 轻量高效)
    #       'mtcnn' (5点, 需要facenet-pytorch)
    #       'retinaface' (更精确, 需要额外配置)
    FACE_DETECTOR_BACKEND = 'mediapipe'
    
    # MTCNN特定设置
    MTCNN_MIN_FACE_SIZE = 20
    
    # 眼睛闭合度检测设置
    EYE_AR_THRESHOLD = 0.25  # 眼睛纵横比阈值
    EYE_AR_CONSEC_FRAMES = 48  # 连续闭眼帧数
    PERCLOS_WINDOW_SIZE = 300  # PERCLOS计算窗口大小（帧数）
    PERCLOS_THRESHOLD = 0.3  # PERCLOS阈值，超过则判定疲劳
    
    # 哈欠检测设置
    YAWN_THRESHOLD = 0.6  # 嘴巴张开阈值（相对于面部高度的比例）
    YAWN_CONSEC_FRAMES = 20  # 连续张嘴帧数
    YAWN_FREQUENCY_WINDOW = 60  # 哈欠频率计算窗口（秒）
    YAWN_FREQUENCY_THRESHOLD = 3  # 哈欠频率阈值（次/分钟）
    
    # 头部姿态估计设置
    HEAD_POSE_THRESHOLD_YAW = 25  # 左右偏角阈值（度）
    HEAD_POSE_THRESHOLD_PITCH = 20  # 上下倾角阈值（度）
    HEAD_POSE_CONSEC_FRAMES = 60  # 头部异常姿态连续帧数
    
    # 报警设置
    ALARM_LEVEL1_DURATION = 3  # 一级报警持续时间（秒）
    ALARM_LEVEL2_DURATION = 5  # 二级报警持续时间（秒）
    ALARM_LEVEL3_DURATION = 10  # 三级报警持续时间（秒）
    
    # 报警声音频率（Hz）
    ALARM_FREQUENCY_LEVEL1 = 1000
    ALARM_FREQUENCY_LEVEL2 = 1500
    ALARM_FREQUENCY_LEVEL3 = 2000
    
    # 报警音量（Windows winsound: 0-1, 其他系统可能不同）
    ALARM_VOLUME_LEVEL1 = 0.5
    ALARM_VOLUME_LEVEL2 = 0.75
    ALARM_VOLUME_LEVEL3 = 1.0
    
    # 疲劳状态评分设置
    FATIGUE_SCORE_NORMAL = 0
    FATIGUE_SCORE_LOW = 1
    FATIGUE_SCORE_MEDIUM = 2
    FATIGUE_SCORE_HIGH = 3
    
    # 模型设置
    MODEL_PATH = "models/"
    MODEL_FILENAME = "fatigue_classifier.pth"
    
    # 深度学习模型设置
    # 运行模式: 'rule' (规则驱动), 'deep' (数据驱动), 'hybrid' (混合)
    RUN_MODE = 'rule'  # 默认使用规则驱动模式，向后兼容
    
    # LSTM/GRU模型参数
    SEQUENCE_LENGTH = 60      # 序列长度（帧数）
    TEMPORAL_FEATURE_DIM = 16  # 时序特征维度
    STEP_SIZE = 30             # 滑动窗口步长
    
    # 模型架构参数
    MODEL_TYPE = 'LSTMClassifier'  # 可选: LSTMClassifier, GRUClassifier, LSTMAttentionClassifier, BiLSTMClassifier
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    DROPOUT = 0.3
    NUM_CLASSES = 4
    
    # 推理设置
    DEEP_PREDICTION_INTERVAL = 10  # 每N帧更新一次深度学习预测（降低延迟）
    
    # 特征提取设置
    FEATURE_DIMENSION = 64  # 特征向量维度（传统特征提取器）
    
    # 训练设置
    TRAIN_NUM_EPOCHS = 50
    TRAIN_BATCH_SIZE = 32
    TRAIN_LEARNING_RATE = 1e-3
    TRAIN_WEIGHT_DECAY = 1e-5
    TRAIN_OPTIMIZER = 'adam'  # 可选: adam, adamw, sgd
    EARLY_STOPPING_PATIENCE = 10
    
    # 数据划分比例
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # 数据增强
    USE_DATA_AUGMENTATION = True
    USE_CLASS_WEIGHTS = False  # 是否使用类别权重处理不平衡
    
    # 显示设置
    SHOW_LANDMARKS = True
    SHOW_EYE_AR = True
    SHOW_HEAD_POSE = True
    SHOW_FATIGUE_STATUS = True
    SHOW_PERCLOS = True
    SHOW_YAWN_COUNT = True
    
    # 保存设置
    SAVE_VIDEO = False
    OUTPUT_VIDEO_PATH = "output/"
    OUTPUT_VIDEO_FILENAME = "fatigue_monitor_output.avi"
    
    # 日志设置
    LOG_ENABLED = True
    LOG_PATH = "logs/"
    LOG_FILENAME = "fatigue_monitor.log"
    LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
    
    # 测试设置
    TEST_MODE = False  # 测试模式，使用视频文件而不是摄像头
    TEST_VIDEO_PATH = "test_videos/"
