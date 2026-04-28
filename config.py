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
    
    # ==========================================================================
    # 端到端像素级检测架构配置 (End-to-End Pixel-Level Detection)
    # ==========================================================================
    # 特点: 不使用硬编码特征（EAR、PERCLOS等），CNN自动学习纹理特征，
    #       LSTM自动学习时序特征，实现从原始像素到疲劳状态的直接映射。
    
    # 端到端检测器选择
    # 可选: 'mtcnn' (稳定可靠，5点关键点), 'yolov8' (更快，需要YOLOv8模型)
    END2END_DETECTOR = 'mtcnn'
    
    # ROI类型配置
    # 选择哪些ROI区域输入CNN-LSTM
    END2END_ROI_TYPES = ['left_eye', 'right_eye', 'mouth']  # 双眼 + 嘴部
    # END2END_ROI_TYPES = ['left_eye', 'right_eye', 'mouth', 'face']  # 包含整脸
    
    # ROI尺寸配置
    # 眼睛ROI尺寸 (height, width)
    END2END_EYE_SIZE = (64, 64)
    # 嘴部ROI尺寸 (height, width)
    END2END_MOUTH_SIZE = (96, 64)
    # 面部ROI尺寸 (height, width)
    END2END_FACE_SIZE = (128, 128)
    
    # ROI预处理
    # 是否使用灰度图（减少计算量，保留纹理信息）
    END2END_GRAYSCALE = True
    # 归一化
    END2END_NORMALIZE = True
    
    # CNN-LSTM模型架构参数
    # CNN部分
    END2END_CNN_LATENT_DIM = 256      # 每个ROI分支的潜在维度
    END2END_CNN_FUSION_DIM = 512       # 多ROI融合后的维度
    # 是否共享双眼的CNN权重（减少参数，提升泛化能力）
    END2END_SHARE_CNN_WEIGHTS = True
    
    # LSTM部分
    END2END_LSTM_HIDDEN_SIZE = 256     # LSTM隐藏层大小
    END2END_LSTM_NUM_LAYERS = 2        # LSTM层数
    END2END_LSTM_DROPOUT = 0.2         # LSTM Dropout
    END2END_BIDIRECTIONAL_LSTM = False  # 是否使用双向LSTM
    
    # 分类头
    END2END_NUM_CLASSES = 4            # 分类类别数
    
    # 序列参数
    # 序列长度（帧数）- 比规则驱动更长，因为CNN需要更多上下文
    END2END_SEQUENCE_LENGTH = 60
    # 滑动窗口步长
    END2END_STEP_SIZE = 30
    # 帧间隔（降采样，减少计算量）
    END2END_FRAME_INTERVAL = 1
    
    # 推理参数
    # 推理间隔（每N帧推理一次，降低延迟）
    END2END_INFERENCE_INTERVAL = 10
    # 预测平滑因子（指数移动平均）
    END2END_PREDICTION_SMOOTHING = 0.7
    
    # 数据预处理参数（离线）
    # 有效帧比例阈值（低于此阈值的视频被丢弃）
    END2END_VALID_FRAME_RATIO = 0.8
    
    # 训练参数
    END2END_TRAIN_NUM_EPOCHS = 50
    END2END_TRAIN_BATCH_SIZE = 16       # 端到端模型通常批次更小
    END2END_TRAIN_LEARNING_RATE = 1e-4  # 端到端学习率通常更小
    END2END_TRAIN_WEIGHT_DECAY = 1e-5
    END2END_TRAIN_OPTIMIZER = 'adam'    # 可选: adam, adamw, sgd
    END2END_EARLY_STOPPING_PATIENCE = 10
    END2END_USE_CLASS_WEIGHTS = False
    
    # 模型保存
    END2END_MODEL_DIR = "models/"
    END2END_MODEL_NAME = "fatigue_end2end"
    
    # 数据目录
    END2END_DATA_DIR = "data/end2end/"
    END2END_VIDEO_DIR = "data/videos/"
    
    # ==========================================================================
    # 红外光谱穿透+深度特征重建融合架构配置
    # ==========================================================================
    # 特点: 利用长春2026年智能座舱普遍配备的近红外(NIR)摄像头，
    #       实现真正物理意义上的"墨镜穿透"。
    #
    # 核心技术:
    #   1. 近红外(NIR)摄像头: 捕捉眼部血管热辐射特征
    #   2. CycleGAN: 将NIR图像翻译为可见光域图像，重建眼睑轮廓
    #   3. ViT-LSTM: 替代光流，预测眼睑运动的时空特征
    #
    # 优势:
    #   - 物理穿透: NIR光可穿透深色墨镜
    #   - 不依赖可见光纹理: 利用血管热辐射特征
    #   - ViT-LSTM替代光流: 端到端学习时空特征
    #   - 对光照不敏感: 强光/低光环境都鲁棒
    # ==========================================================================
    
    # 是否启用NIR穿透架构
    # 可选: True (启用), False (禁用，使用传统方法)
    NIR_PENETRATION_ENABLED = False  # 默认禁用，需要配置NIR摄像头
    
    # NIR摄像头配置
    # 如果有独立的NIR摄像头，设置其索引；否则使用主摄像头
    NIR_CAMERA_INDEX = None  # None表示使用主摄像头，或设置为独立摄像头索引如 1
    
    # 图像尺寸配置
    NIR_IMG_SIZE = 64  # NIR图像处理尺寸
    
    # ========== 模型选择配置 ==========
    
    # 是否使用CycleGAN进行NIR→可见光翻译
    # 可选: True (使用GAN翻译), False (使用轻量级颜色映射)
    NIR_USE_GAN = False  # 默认禁用，需要预训练GAN模型
    
    # 是否使用ViT-LSTM进行时序预测
    # 可选: True (使用ViT-LSTM替代光流), False (使用传统光流方法)
    NIR_USE_VIT_LSTM = False  # 默认禁用，需要预训练模型
    
    # ========== 模型路径配置 ==========
    
    # CycleGAN模型目录
    # 目录下应包含:
    #   - G_NIR_to_Visible.pth
    #   - G_Visible_to_NIR.pth
    #   - D_NIR.pth (可选)
    #   - D_Visible.pth (可选)
    NIR_GAN_MODEL_DIR = "models/nir_gan/"
    
    # ViT-LSTM模型路径
    NIR_VIT_LSTM_MODEL_PATH = "models/nir_vit_lstm/vit_lstm_model.pth"
    
    # ========== 预处理配置 ==========
    
    # 非局部均值去噪参数
    NIR_NLMD_H = 10.0
    NIR_NLMD_TEMPLATE_WINDOW = 7
    NIR_NLMD_SEARCH_WINDOW = 21
    
    # CLAHE参数
    NIR_CLAHE_CLIP_LIMIT = 2.0
    NIR_CLAHE_GRID_SIZE = 8
    
    # 血管增强参数
    NIR_VESSEL_SIGMA_START = 1.0
    NIR_VESSEL_SIGMA_END = 4.0
    NIR_VESSEL_SIGMA_STEP = 0.5
    
    # 高斯金字塔层数
    NIR_PYRAMID_LEVELS = 3
    
    # ========== 穿透状态检测配置 ==========
    
    # 血管响应阈值（判断是否穿透成功）
    NIR_VESSEL_RESPONSE_THRESHOLD = 0.3
    
    # 亮度阈值（判断墨镜类型）
    NIR_BRIGHTNESS_THRESHOLD_DARK = 100
    NIR_BRIGHTNESS_THRESHOLD_TRANSPARENT = 150
    
    # 对比度阈值
    NIR_CONTRAST_THRESHOLD_LOW = 20
    NIR_CONTRAST_THRESHOLD_HIGH = 40
    
    # 边缘密度阈值
    NIR_EDGE_DENSITY_THRESHOLD = 0.05
    
    # ========== 睁开程度阈值（兼容传统EAR系统） ==========
    
    # 睁开程度阈值（0.0-1.0）
    # 对应传统EAR的映射:
    #   0.0 (完全闭合) -> ~0.10
    #   0.5 (半睁) -> ~0.22
    #   1.0 (完全睁开) -> ~0.35
    NIR_OPENNESS_THRESHOLD_CLOSED = 0.30  # 低于此值视为闭合
    NIR_OPENNESS_THRESHOLD_OPEN = 0.60    # 高于此值视为睁开
    # 中间值视为半睁
    
    # ========== 眨眼检测配置 ==========
    
    # 眨眼置信度阈值
    NIR_BLINK_CONFIDENCE_THRESHOLD = 0.5
    
    # 垂直运动比率阈值（判断眨眼）
    NIR_BLINK_VERTICAL_RATIO = 2.0
    
    # ========== 平滑配置 ==========
    
    # 睁开程度平滑因子（指数移动平均）
    NIR_OPENNESS_SMOOTHING = 0.7
    
    # 状态平滑帧数
    NIR_STATE_SMOOTH_FRAMES = 3
    
    # ========== 序列配置 ==========
    
    # ViT-LSTM序列长度
    NIR_VIT_LSTM_SEQUENCE_LENGTH = 16
    
    # 历史记录长度
    NIR_HISTORY_LENGTH = 100
    
    # ==========================================================================
    # 系统架构对比
    # ==========================================================================
    # 规则驱动 (Rule-Based):
    #   - 特征提取: 硬编码（EAR、PERCLOS、MAR等）
    #   - 分类: 规则评分
    #   - 优点: 可解释性强、无需训练
    #   - 缺点: 固定阈值、适应性差、墨镜失效
    #
    # 数据驱动 (Data-Driven):
    #   - 特征提取: 硬编码特征
    #   - 分类: LSTM/GRU
    #   - 优点: 学习时序模式、个性化适配
    #   - 缺点: 仍依赖手工特征、墨镜失效
    #
    # 端到端 (End-to-End):
    #   - 特征提取: CNN自动学习纹理特征
    #   - 分类: CNN-LSTM
    #   - 优点: 像素直接映射、自动特征、鲁棒性强
    #   - 缺点: 需要大量数据、可解释性弱、计算量大、墨镜失效
    #
    # NIR穿透架构 (NIR Penetration - 本项目新增):
    #   - 摄像头: 近红外(NIR)摄像头
    #   - 特征来源: 血管热辐射特征
    #   - 图像翻译: CycleGAN (NIR → Visible)
    #   - 时序预测: ViT-LSTM (替代光流)
    #   - 优点: 
    #       * 物理穿透深色墨镜
    #       * 不依赖可见光纹理
    #       * 对光照不敏感（强光/低光都鲁棒）
    #       * ViT-LSTM端到端学习时空特征
    #   - 缺点:
    #       * 需要NIR摄像头硬件
    #       * 预训练模型效果依赖训练数据
    #       * 计算量较大（可选轻量级方案）
    # ==========================================================================
