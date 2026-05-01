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
    # NIR穿透架构 (NIR Penetration):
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
    
    # ==========================================================================
    # 多光谱融合感知+环境自适应推理架构配置
    # ==========================================================================
    # 特点: 针对长春昼夜温差大、光照变化剧烈的特殊环境，
    #       实现双流输入+Cross-Attention融合+环境感知门控的完整解决方案。
    #
    # 核心升级:
    #   1. 双流输入: 可见光+NIR双摄像头同步捕获
    #   2. Cross-Attention融合: 动态权重融合两路特征
    #      - 强光下: 侧重NIR热辐射特征
    #      - 暗光下: 侧重可见光纹理特征
    #   3. 环境感知门控: 根据光照/时间动态调整阈值
    # ==========================================================================
    
    # 是否启用多光谱融合架构
    # 可选: True (启用), False (禁用，使用传统或NIR架构)
    MULTI_SPECTRAL_ENABLED = False  # 默认禁用，需要双光谱摄像头硬件
    
    # ========== 双光谱摄像头配置 ==========
    
    # 可见光摄像头索引
    MULTI_SPECTRAL_VISIBLE_CAMERA_INDEX = 0
    
    # NIR近红外摄像头索引
    MULTI_SPECTRAL_NIR_CAMERA_INDEX = 1
    
    # 帧分辨率
    MULTI_SPECTRAL_FRAME_WIDTH = 640
    MULTI_SPECTRAL_FRAME_HEIGHT = 480
    
    # 模型输入图像大小
    MULTI_SPECTRAL_IMG_SIZE = 64
    
    # ========== 传感器配置 ==========
    
    # 光照传感器类型
    # 可选: 'simulated' (模拟，根据时间), 'bh1750' (硬件BH1750), 'tsl2561' (硬件TSL2561), 'camera' (从摄像头估计)
    MULTI_SPECTRAL_SENSOR_TYPE = 'simulated'
    
    # 是否使用光照传感器
    MULTI_SPECTRAL_USE_ILLUMINATION_SENSOR = True
    
    # 光照传感器I2C地址（硬件传感器用）
    MULTI_SPECTRAL_SENSOR_I2C_ADDRESS = 0x23
    
    # ========== 模型选择配置 ==========
    
    # 是否使用Cross-Attention融合
    # 可选: True (使用深度融合), False (使用简单加权融合)
    MULTI_SPECTRAL_USE_CROSS_ATTENTION = True
    
    # 是否使用环境感知门控
    # 可选: True (动态调整阈值), False (使用静态阈值)
    MULTI_SPECTRAL_USE_ENVIRONMENTAL_GATING = True
    
    # 是否使用可学习融合权重
    # 可选: True (根据特征学习权重), False (仅使用光照映射)
    MULTI_SPECTRAL_USE_LEARNABLE_FUSION = True
    
    # ========== 模型路径配置 ==========
    
    # Cross-Attention融合模型路径
    MULTI_SPECTRAL_FUSION_MODEL_PATH = "models/multi_spectral/fusion_model.pth"
    
    # 门控网络模型路径（可选）
    MULTI_SPECTRAL_GATING_MODEL_PATH = "models/multi_spectral/gating_model.pth"
    
    # ========== Cross-Attention模型参数 ==========
    
    # ViT参数
    MULTI_SPECTRAL_VIT_PATCH_SIZE = 8
    MULTI_SPECTRAL_VIT_EMBED_DIM = 256
    MULTI_SPECTRAL_VIT_DEPTH = 4
    MULTI_SPECTRAL_VIT_NUM_HEADS = 8
    
    # Dropout
    MULTI_SPECTRAL_DROPOUT = 0.1
    
    # ========== 环境感知门控参数 ==========
    
    # 适应速率（越大越快适应）
    MULTI_SPECTRAL_ADAPTATION_RATE = 0.3
    
    # 历史窗口大小
    MULTI_SPECTRAL_HISTORY_WINDOW = 100
    
    # ========== 基础阈值配置（环境门控会动态调整这些值） ==========
    
    # 眼睛闭合/睁开基础阈值
    MULTI_SPECTRAL_BASE_THRESHOLD_CLOSED = 0.30
    MULTI_SPECTRAL_BASE_THRESHOLD_OPEN = 0.60
    
    # 眨眼基础置信度阈值
    MULTI_SPECTRAL_BASE_BLINK_THRESHOLD = 0.5
    
    # PERCLOS基础阈值
    MULTI_SPECTRAL_BASE_PERCLOS_THRESHOLD = 0.3
    
    # 疲劳分数基础阈值
    MULTI_SPECTRAL_BASE_FATIGUE_THRESHOLD = 2.0
    
    # ========== 环境自适应调整幅度 ==========
    
    # 暗光环境调整
    # 人眼可能半睁适应黑暗，降低阈值
    MULTI_SPECTRAL_DARK_THRESHOLD_CLOSED = 0.25   # 闭合阈值降低
    MULTI_SPECTRAL_DARK_THRESHOLD_OPEN = 0.55     # 睁开阈值降低
    MULTI_SPECTRAL_DARK_BLINK_THRESHOLD = 0.6     # 眨眼置信度提高（图像噪声大）
    MULTI_SPECTRAL_DARK_VISIBLE_WEIGHT = 0.7       # 可见光权重
    MULTI_SPECTRAL_DARK_NIR_WEIGHT = 0.3           # NIR权重
    MULTI_SPECTRAL_DARK_ADAPTATION_FACTOR = 0.8    # 灵敏度降低
    
    # 低光环境调整
    MULTI_SPECTRAL_LOW_THRESHOLD_CLOSED = 0.28
    MULTI_SPECTRAL_LOW_THRESHOLD_OPEN = 0.58
    MULTI_SPECTRAL_LOW_BLINK_THRESHOLD = 0.55
    MULTI_SPECTRAL_LOW_VISIBLE_WEIGHT = 0.6
    MULTI_SPECTRAL_LOW_NIR_WEIGHT = 0.4
    MULTI_SPECTRAL_LOW_ADAPTATION_FACTOR = 0.9
    
    # 正常光照环境（使用基础值）
    MULTI_SPECTRAL_NORMAL_VISIBLE_WEIGHT = 0.5
    MULTI_SPECTRAL_NORMAL_NIR_WEIGHT = 0.5
    MULTI_SPECTRAL_NORMAL_ADAPTATION_FACTOR = 1.0
    
    # 明亮环境调整
    # 可能眯眼，提高阈值
    MULTI_SPECTRAL_BRIGHT_THRESHOLD_CLOSED = 0.35   # 闭合阈值提高
    MULTI_SPECTRAL_BRIGHT_THRESHOLD_OPEN = 0.65     # 睁开阈值提高
    MULTI_SPECTRAL_BRIGHT_BLINK_THRESHOLD = 0.45    # 眨眼置信度降低（强光下频繁眨眼）
    MULTI_SPECTRAL_BRIGHT_VISIBLE_WEIGHT = 0.3       # 可见光权重降低
    MULTI_SPECTRAL_BRIGHT_NIR_WEIGHT = 0.7           # NIR权重提高
    MULTI_SPECTRAL_BRIGHT_ADAPTATION_FACTOR = 1.1    # 灵敏度提高
    
    # 极端强光环境调整
    MULTI_SPECTRAL_EXTREME_THRESHOLD_CLOSED = 0.40   # 闭合阈值显著提高
    MULTI_SPECTRAL_EXTREME_THRESHOLD_OPEN = 0.70     # 睁开阈值显著提高
    MULTI_SPECTRAL_EXTREME_BLINK_THRESHOLD = 0.40    # 眨眼置信度进一步降低
    MULTI_SPECTRAL_EXTREME_VISIBLE_WEIGHT = 0.1       # 可见光权重极低（过曝）
    MULTI_SPECTRAL_EXTREME_NIR_WEIGHT = 0.9           # NIR权重极高
    MULTI_SPECTRAL_EXTREME_ADAPTATION_FACTOR = 1.2    # 灵敏度显著提高
    
    # ========== 时间段疲劳敏感性调整 ==========
    # 夜间驾驶更容易疲劳，降低疲劳阈值
    
    # 夜间时间段 (20:00 - 06:00)
    MULTI_SPECTRAL_NIGHT_PERCLOS_THRESHOLD = 0.25     # PERCLOS阈值降低
    MULTI_SPECTRAL_NIGHT_FATIGUE_THRESHOLD = 1.5      # 疲劳阈值降低
    
    # 黎明/黄昏时间段 (06:00-08:00, 18:00-20:00)
    MULTI_SPECTRAL_TRANSITION_PERCLOS_THRESHOLD = 0.28
    MULTI_SPECTRAL_TRANSITION_FATIGUE_THRESHOLD = 1.8
    
    # 白天时间段 (其他时间)
    MULTI_SPECTRAL_DAY_PERCLOS_THRESHOLD = 0.30
    MULTI_SPECTRAL_DAY_FATIGUE_THRESHOLD = 2.0
    
    # ========== 平滑配置 ==========
    
    # 睁开程度平滑因子
    MULTI_SPECTRAL_OPENNESS_SMOOTHING = 0.7
    
    # 阈值平滑因子
    MULTI_SPECTRAL_THRESHOLD_SMOOTHING = 0.3
    
    # ========== 对齐配置 ==========
    
    # 图像对齐方法
    # 可选: 'homography' (单应性), 'affine' (仿射), 'translation' (平移)
    MULTI_SPECTRAL_ALIGN_METHOD = 'homography'
    
    # 最大特征点数
    MULTI_SPECTRAL_ALIGN_MAX_FEATURES = 500
    
    # ========== 光照强度到条件的映射（lux） ==========
    # 这些值会被光照传感器使用
    
    # 暗光阈值（夜间）
    MULTI_SPECTRAL_LUX_DARK = 50
    
    # 低光阈值（黄昏/黎明）
    MULTI_SPECTRAL_LUX_LOW = 500
    
    # 正常光照阈值（室内/阴天）
    MULTI_SPECTRAL_LUX_NORMAL = 5000
    
    # 明亮阈值（晴天室外）
    MULTI_SPECTRAL_LUX_BRIGHT = 50000
    
    # 超过此值为极端强光（直射阳光）
    MULTI_SPECTRAL_LUX_EXTREME = 100000
    
    # ========== 特征融合权重映射（基于光照评分0.0-1.0） ==========
    # 这些值定义了不同光照评分下的模态权重
    
    # 光照评分 -> 可见光权重映射
    # 评分0.0(最暗) -> 0.7
    # 评分0.5(正常) -> 0.5
    # 评分1.0(最亮) -> 0.1
    MULTI_SPECTRAL_WEIGHT_MAPPING_VISIBLE = {
        0.0: 0.7,
        0.25: 0.65,
        0.5: 0.5,
        0.75: 0.3,
        1.0: 0.1
    }
    
    # ========== 架构总览 ==========
    #
    # 多光谱融合感知架构层次:
    # ┌─────────────────────────────────────────────────────────────┐
    # │ Level 5: 决策层 (Decision Layer)                              │
    # │   - EnvironmentalDecisionMaker                                │
    # │   - 眼睛状态决策、疲劳状态决策                                  │
    # └─────────────────────────────────────────────────────────────┘
    #                              │
    # ┌─────────────────────────────────────────────────────────────┐
    # │ Level 4: 环境感知门控层 (Environmental Gating Layer)          │
    # │   - EnvironmentalGating                                       │
    # │   - 光照传感器、环境状态估计、动态阈值调整                      │
    # └─────────────────────────────────────────────────────────────┘
    #                              │
    # ┌─────────────────────────────────────────────────────────────┐
    # │ Level 3: Cross-Attention融合层                               │
    # │   - CrossAttentionFusionNetwork                              │
    # │   - DualStreamViT、CrossAttentionTransformerBlock            │
    # │   - DynamicFusionLayer                                       │
    # └─────────────────────────────────────────────────────────────┘
    #                              │
    # ┌─────────────────────────────────────────────────────────────┐
    # │ Level 2: 预处理与对齐层                                       │
    # │   - DualSpectralPreprocessor                                 │
    # │   - DualSpectralAligner                                      │
    # │   - 低光增强、NIR增强、图像对齐                                │
    # └─────────────────────────────────────────────────────────────┘
    #                              │
    # ┌─────────────────────────────────────────────────────────────┐
    # │ Level 1: 输入层 (Input Layer)                                │
    # │   - DualSpectralCameraManager                                │
    # │   - 可见光摄像头 + NIR摄像头同步捕获                          │
    # │   - IlluminationSensor                                       │
    # └─────────────────────────────────────────────────────────────┘
    #
    # ==========================================================================
    
    # ==========================================================================
    # 模型量化加速配置 (Model Quantization & Acceleration)
    # ==========================================================================
    # 适配长春智能座舱的异构计算芯片（地平线J5、华为昇腾等）
    # 目标：车规级环境下达到30FPS实时性
    # ==========================================================================
    
    # 是否启用模型量化加速
    QUANTIZATION_ENABLED = False  # 默认禁用，需要根据硬件平台配置
    
    # 目标硬件平台
    # 可选: 'cpu', 'cuda', 'onnx_cpu', 'onnx_cuda', 'tensorrt', 'ascend', 'horizon', 'auto'
    QUANTIZATION_TARGET_PLATFORM = 'auto'
    
    # 量化模式
    # 可选: 'fp32', 'fp16', 'int8', 'int8_qat'
    QUANTIZATION_MODE = 'fp16'  # 默认使用FP16，平衡精度和性能
    
    # ========== ONNX配置 ==========
    
    # ONNX算子集版本
    QUANTIZATION_ONNX_OPSET_VERSION = 11
    
    # 是否简化ONNX模型
    QUANTIZATION_ONNX_SIMPLIFY = True
    
    # ONNX Runtime线程配置
    QUANTIZATION_ONNX_INTRA_OP_THREADS = 4
    QUANTIZATION_ONNX_INTER_OP_THREADS = 1
    
    # ========== TensorRT配置 ==========
    
    # TensorRT最大工作空间 (字节)
    # 1GB = 1 << 30, 2GB = 1 << 31
    QUANTIZATION_TRT_MAX_WORKSPACE = 1 << 30  # 1GB
    
    # INT8量化校准数据大小
    QUANTIZATION_TRT_CALIBRATION_BATCHES = 100
    
    # ========== 华为昇腾配置 ==========
    
    # 昇腾模型输出路径
    QUANTIZATION_ASCEND_OUTPUT_PATH = 'models/ascend/'
    
    # 昇腾ATC工具配置
    QUANTIZATION_ASCEND_SOC_VERSION = 'Ascend310'  # 可选: Ascend310, Ascend910, Ascend310B
    
    # 输入格式
    QUANTIZATION_ASCEND_INPUT_FORMAT = 'NCHW'
    
    # ========== 地平线J5配置 ==========
    
    # 地平线模型输出路径
    QUANTIZATION_HORIZON_OUTPUT_PATH = 'models/horizon/'
    
    # 地平线工具链版本
    QUANTIZATION_HORIZON_TOOLCHAIN_VERSION = '1.8.0'
    
    # 量化精度
    QUANTIZATION_HORIZON_PRECISION = 'int8'  # 地平线推荐INT8
    
    # ========== 性能目标 ==========
    
    # 目标帧率 (FPS)
    QUANTIZATION_TARGET_FPS = 30.0
    
    # 目标单帧推理时间 (毫秒)
    QUANTIZATION_TARGET_INFERENCE_MS = 1000.0 / 30.0  # ~33.33ms
    
    # 基准测试参数
    QUANTIZATION_BENCHMARK_WARMUP_RUNS = 10
    QUANTIZATION_BENCHMARK_TEST_RUNS = 100
    
    # ========== 模型路径配置 ==========
    
    # 原始PyTorch模型路径
    QUANTIZATION_ORIGINAL_MODEL_PATH = 'models/fatigue_classifier.pth'
    
    # 导出模型目录
    QUANTIZATION_EXPORT_DIR = 'models/quantized/'
    
    # ONNX模型路径
    QUANTIZATION_ONNX_MODEL_PATH = 'models/quantized/fatigue_model.onnx'
    
    # TensorRT引擎路径
    QUANTIZATION_TRT_ENGINE_PATH = 'models/quantized/fatigue_model_fp16.engine'
    
    # INT8 TensorRT引擎路径
    QUANTIZATION_TRT_INT8_ENGINE_PATH = 'models/quantized/fatigue_model_int8.engine'
    
    # ==========================================================================
    # 云端-车端协同主动学习配置 (Cloud-Edge Active Learning)
    # ==========================================================================
    # 构建"云端-车端"协同的主动学习闭环
    # - 车端：难例自动挖掘与上传
    # - 云端：GAN数据扩充与模型迭代
    # - OTA：模型版本管理与更新
    # ==========================================================================
    
    # 是否启用主动学习
    ACTIVE_LEARNING_ENABLED = False  # 默认禁用，需要云端基础设施
    
    # 车辆ID（用于云端识别）
    ACTIVE_LEARNING_VEHICLE_ID = 'CC-001'  # Changchun-001
    
    # ========== 难例挖掘配置 ==========
    
    # 难例置信度阈值（低于此值视为难例）
    ACTIVE_LEARNING_CONFIDENCE_THRESHOLD = 0.4
    
    # 极端光照阈值
    ACTIVE_LEARNING_EXTREME_ILLUMINATION_LOW = 0.1
    ACTIVE_LEARNING_EXTREME_ILLUMINATION_HIGH = 0.95
    
    # 预测冲突比例阈值
    ACTIVE_LEARNING_PREDICTION_CONFLICT_RATIO = 0.3
    
    # 严重程度阈值
    ACTIVE_LEARNING_SEVERITY_THRESHOLD = 0.5
    
    # 最大缓存难例数量
    ACTIVE_LEARNING_MAX_CACHE_SIZE = 1000
    
    # ========== 长春地域特定难例类型配置 ==========
    
    # 是否启用冬季遮挡检测
    ACTIVE_LEARNING_WINTER_OCCLUSION_DETECTION = True
    
    # 冬季温度阈值（摄氏度，低于此值可能有厚重冬装）
    ACTIVE_LEARNING_WINTER_TEMPERATURE_THRESHOLD = 0.0
    
    # 冬季月份（可能下雪）
    ACTIVE_LEARNING_WINTER_MONTHS = [11, 12, 1, 2, 3]  # 11月-3月
    
    # 强逆光检测阈值
    ACTIVE_LEARNING_BACKLIGHT_ILLUMINATION_THRESHOLD = 80000  # lux
    
    # ========== 上传配置 ==========
    
    # 云端端点地址
    ACTIVE_LEARNING_CLOUD_ENDPOINT = ''  # 例如: 'https://v2x.changchun.gov.cn/api'
    
    # 上传间隔（秒）
    ACTIVE_LEARNING_UPLOAD_INTERVAL = 300  # 5分钟
    
    # 每批最大上传数量
    ACTIVE_LEARNING_MAX_UPLOAD_BATCH = 50
    
    # 本地缓存目录
    ACTIVE_LEARNING_CACHE_DIR = './edge_cache/hard_examples/'
    
    # 模型缓存目录
    ACTIVE_LEARNING_MODEL_CACHE_DIR = './edge_cache/models/'
    
    # 是否启用后台自动上传
    ACTIVE_LEARNING_BACKGROUND_UPLOAD_ENABLED = True
    
    # ========== GAN数据扩充配置 ==========
    
    # 是否使用GAN数据扩充
    ACTIVE_LEARNING_USE_GAN_AUGMENTATION = True
    
    # 每个难例生成的变体数量
    ACTIVE_LEARNING_GAN_VARIATIONS_PER_EXAMPLE = 5
    
    # GAN生成器模型路径
    ACTIVE_LEARNING_GAN_GENERATOR_PATH = 'models/gan/generator.pth'
    
    # 简单数据增强类型（无GAN时使用）
    ACTIVE_LEARNING_SIMPLE_AUGMENTATIONS = [
        'brightness',   # 亮度调整
        'contrast',     # 对比度调整
        'noise',        # 添加噪声
        'rotate'        # 小角度旋转
    ]
    
    # ========== 模型版本管理配置 ==========
    
    # 自动检查模型更新间隔（秒）
    ACTIVE_LEARNING_MODEL_CHECK_INTERVAL = 3600  # 1小时
    
    # 是否自动下载更新
    ACTIVE_LEARNING_AUTO_DOWNLOAD_UPDATE = True
    
    # 是否自动部署新版本
    ACTIVE_LEARNING_AUTO_DEPLOY = False  # 手动确认部署
    
    # 当前运行的模型版本
    ACTIVE_LEARNING_CURRENT_MODEL_VERSION = 'v1.0.0'
    
    # ==========================================================================
    # V2X云控平台配置 (V2X Cloud Control Platform)
    # ==========================================================================
    # 接入长春市智能网联汽车云控平台
    # 利用V2X技术获取周边环境光照与天气数据
    # 实现从"单车视觉感知"向"群体环境预判"的跨越
    # ==========================================================================
    
    # 是否启用V2X云控平台
    V2X_ENABLED = False  # 默认禁用，需要V2X硬件支持
    
    # 车辆ID
    V2X_VEHICLE_ID = 'CC-001'
    
    # ========== 连接配置 ==========
    
    # 云控平台地址
    V2X_CLOUD_ENDPOINT = ''  # 例如: 'https://v2x.changchun.gov.cn'
    
    # 连接类型
    # 可选: 'dsrc', 'lte_v2x', '5g_v2x', 'cloud'
    V2X_CONNECTION_TYPE = '5g_v2x'
    
    # 是否启用模拟模式（无真实V2X设备时使用）
    V2X_SIMULATION_MODE = True
    
    # ========== 数据接收配置 ==========
    
    # 数据接收轮询间隔（毫秒）
    V2X_POLL_INTERVAL_MS = 100
    
    # 缓存大小
    V2X_CACHE_SIZE = 1000
    
    # ========== 周边车辆数据配置 ==========
    
    # 周边车辆搜索半径（公里）
    V2X_NEARBY_VEHICLES_RADIUS_KM = 1.0
    
    # 最大返回车辆数量
    V2X_MAX_NEARBY_VEHICLES = 20
    
    # ========== 光照数据配置 ==========
    
    # RSU光照数据搜索半径（公里）
    V2X_ILLUMINATION_RADIUS_KM = 2.0
    
    # 光照变化预警阈值（lux/秒）
    V2X_ILLUMINATION_CHANGE_ALERT_THRESHOLD = 100
    
    # 隧道/树荫光照突变检测阈值（lux）
    V2X_ILLUMINATION_ABRUPT_CHANGE_THRESHOLD = 10000
    
    # ========== 天气数据配置 ==========
    
    # RSU天气数据搜索半径（公里）
    V2X_WEATHER_RADIUS_KM = 5.0
    
    # 长春市区域边界（用于模拟数据）
    V2X_CHANGCHUN_BOUNDS = {
        'min_lat': 43.5,
        'max_lat': 44.5,
        'min_lon': 125.0,
        'max_lon': 126.0
    }
    
    # 长春市中心坐标
    V2X_CHANGCHUN_CENTER = {
        'lat': 43.88,
        'lon': 125.32
    }
    
    # ========== 群体环境预判配置 ==========
    
    # 预判半径（公里）
    V2X_PREDICTION_RADIUS_KM = 2.0
    
    # 预判时间（秒）
    V2X_PREDICTION_LOOKAHEAD_SECONDS = 30.0
    
    # 光照趋势历史长度
    V2X_ILLUMINATION_HISTORY_LENGTH = 50
    
    # 预判历史长度
    V2X_PREDICTION_HISTORY_LENGTH = 100
    
    # ========== 预警配置 ==========
    
    # 隧道入口预警提前时间（秒）
    V2X_TUNNEL_ALERT_TIME_SECONDS = 10.0
    
    # 隧道入口预警提前距离（公里）
    V2X_TUNNEL_ALERT_DISTANCE_KM = 0.5
    
    # 日落光照增强提前时间（秒）
    V2X_SUNSET_ENHANCE_TIME_SECONDS = 1800  # 30分钟
    
    # ========== 长春市冬季特殊配置 ==========
    
    # 是否启用冬季模式
    V2X_WINTER_MODE_ENABLED = True
    
    # 冬季自动检测月份
    V2X_WINTER_MONTHS = [11, 12, 1, 2, 3]
    
    # 积雪路面预警温度阈值（摄氏度）
    V2X_SNOW_WARNING_TEMPERATURE = 2.0
    
    # 冰雪反射光照系数
    V2X_SNOW_REFLECTION_FACTOR = 0.5  # 雪地反射增加50%光照
    
    # ========== 回调配置 ==========
    
    # 是否启用消息回调
    V2X_ENABLE_CALLBACKS = True
    
    # 回调类型
    V2X_CALLBACK_TYPES = [
        'all',          # 所有消息
        'illumination', # 光照数据
        'weather',      # 天气数据
        'vehicle'       # 车辆数据
    ]
    
    # ==========================================================================
    # 完整系统架构总览
    # ==========================================================================
    #
    # 长春市L4级驾驶员辅助安全底座架构：
    #
    # ┌─────────────────────────────────────────────────────────────────────────┐
    # │                        应用层 (Application Layer)                         │
    # │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐   │
    # │  │  疲劳检测     │  │  预警系统     │  │  数据记录     │  │  OTA更新     │   │
    # │  │  FatigueDet  │  │  AlertSystem │  │  DataLogger  │  │  OTAManager  │   │
    # │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘   │
    # └─────────────────────────────────────────────────────────────────────────┘
    #                                    │
    # ┌─────────────────────────────────────────────────────────────────────────┐
    # │                        决策层 (Decision Layer)                            │
    # │  ┌─────────────────────────────────────────────────────────────────────┐ │
    # │  │  EnvironmentalDecisionMaker + GroupEnvironmentPredictor              │ │
    # │  │  - 眼睛状态决策 (open/closed/blinking)                               │ │
    # │  │  - 疲劳状态决策 (alert/mild/moderate/severe)                        │ │
    # │  │  - 群体环境预判 (V2X数据融合)                                         │ │
    # │  │  - 光照/天气/路面综合判断                                             │ │
    # │  └─────────────────────────────────────────────────────────────────────┘ │
    # └─────────────────────────────────────────────────────────────────────────┘
    #                                    │
    # ┌─────────────────────────────────────────────────────────────────────────┐
    # │                     环境感知门控层 (Environmental Gating Layer)           │
    # │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐         │
    # │  │ Environmental-  │  │ Illumination-   │  │ HardExample-    │         │
    # │  │ Gating          │  │ Sensor          │  │ Miner           │         │
    # │  │                 │  │                 │  │                 │         │
    # │  │ - 动态阈值调整   │  │ - 硬件传感器     │  │ - 低置信度检测   │         │
    # │  │ - 光照权重调整   │  │ - 摄像头估计     │  │ - 极端光照检测   │         │
    # │  │ - 冬季模式触发   │  │ - 模拟传感器     │  │ - 遮挡检测       │         │
    # │  │ - 雾天模式触发   │  │                 │  │ - 预测冲突检测   │         │
    # │  └─────────────────┘  └─────────────────┘  └─────────────────┘         │
    # └─────────────────────────────────────────────────────────────────────────┘
    #                                    │
    # ┌─────────────────────────────────────────────────────────────────────────┐
    # │                    特征融合层 (Feature Fusion Layer)                      │
    # │  ┌─────────────────────────────────────────────────────────────────────┐ │
    # │  │ CrossAttentionFusionNetwork                                          │ │
    # │  │                                                                       │ │
    # │  │ DualStreamViT:                                                        │ │
    # │  │   - 可见光流 + NIR流                                                  │ │
    # │  │   - 共享Patch嵌入                                                     │ │
    # │  │   - Cross-Attention跨模态交互                                         │ │
    # │  │                                                                       │ │
    # │  │ DynamicFusionLayer:                                                   │ │
    # │  │   - 光照映射权重 (暗光→可见光权重高)                                   │ │
    # │  │   - 可学习融合门控 (可选)                                             │ │
    # │  │   - 多任务输出 (状态/睁开度/眨眼)                                     │ │
    # │  └─────────────────────────────────────────────────────────────────────┘ │
    # └─────────────────────────────────────────────────────────────────────────┘
    #                                    │
    # ┌─────────────────────────────────────────────────────────────────────────┐
    # │                      输入层 (Input Layer)                                 │
    # │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐         │
    # │  │ DualSpectral-   │  │ ChangchunV2X-   │  │ CloudEdge-      │         │
    # │  │ CameraManager   │  │ Client          │  │ Coordinator     │         │
    # │  │                 │  │                 │  │                 │         │
    # │  │ - 可见光摄像头   │  │ - 周边车辆数据  │  │ - 难例上传       │         │
    # │  │ - NIR摄像头      │  │ - RSU光照数据   │  │ - 模型下载       │         │
    # │  │ - 同步捕获       │  │ - RSU天气数据   │  │ - 版本管理       │         │
    # │  │ - 图像对齐       │  │ - 群体预判      │  │ - OTA更新        │         │
    # │  └─────────────────┘  └─────────────────┘  └─────────────────┘         │
    # └─────────────────────────────────────────────────────────────────────────┘
    #                                    │
    # ┌─────────────────────────────────────────────────────────────────────────┐
    # │                      云端 (Cloud Platform)                               │
    # │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐         │
    # │  │  训练平台        │  │  数据平台        │  │  OTA平台         │         │
    # │  │ Training        │  │ Data            │  │ OTA             │         │
    # │  │ Platform        │  │ Platform        │  │ Platform        │         │
    # │  │                 │  │                 │  │                 │         │
    # │  │ - 模型重训练     │  │ - 难例存储       │  │ - 版本管理       │         │
    # │  │ - 微调           │  │ - GAN数据扩充    │  │ - 灰度发布       │         │
    # │  │ - 验证测试       │  │ - 标注工具       │  │ - 全量推送       │         │
    # │  └─────────────────┘  └─────────────────┘  └─────────────────┘         │
    # └─────────────────────────────────────────────────────────────────────────┘
    #
    # ==========================================================================
    
    # ==========================================================================
    # 系统架构对比（最终版）
    # ==========================================================================
    
    # 架构演进：
    # V1.0 - 规则驱动 (Rule-Based):
    #   - 特征: EAR、PERCLOS、MAR等硬编码
    #   - 局限: 固定阈值、适应性差、墨镜失效
    
    # V2.0 - 数据驱动 (Data-Driven):
    #   - 特征: 硬编码特征
    #   - 分类: LSTM/GRU
    #   - 局限: 仍依赖手工特征、墨镜失效
    
    # V3.0 - 端到端 (End-to-End):
    #   - 特征: CNN自动学习纹理特征
    #   - 分类: CNN-LSTM
    #   - 局限: 需要大量数据、墨镜失效
    
    # V4.0 - NIR穿透架构 (NIR Penetration):
    #   - 摄像头: 近红外(NIR)摄像头
    #   - 特征: 血管热辐射特征
    #   - 图像翻译: CycleGAN (NIR → Visible)
    #   - 时序预测: ViT-LSTM (替代光流)
    #   - 优势: 物理穿透深色墨镜、对光照不敏感
    #   - 局限: 单模态、无环境感知
    
    # V5.0 - 多光谱融合感知 (Multi-Spectral Fusion) - 当前
    #   - 输入: 可见光+NIR双流同步输入
    #   - 融合: Cross-Attention动态融合
    #   - 门控: 环境感知门控动态调整阈值
    #   - 优势: 全光照范围自适应、平滑过渡
    
    # V6.0 - 量化加速+主动学习+V2X群体预判 (Quantization + AL + V2X) - 当前升级
    #   - 量化加速: ONNX/TensorRT/昇腾/地平线适配，30FPS实时
    #   - 主动学习: 云端-车端协同，难例自动挖掘，GAN扩充
    #   - V2X群体预判: 长春市智能网联平台接入，群体环境预判
    #   - 目标: 长春地域适应性的L4级驾驶员辅助安全底座
    
    # ==========================================================================
