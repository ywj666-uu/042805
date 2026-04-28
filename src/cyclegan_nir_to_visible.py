"""
CycleGAN红外到可见光翻译模型
将近红外(NIR)图像翻译为可见光域图像，从而在墨镜遮挡下重建眼睑轮廓

核心思想：
1. 学习NIR域 → 可见光域的映射
2. 循环一致性损失确保翻译是可逆的
3. 身份损失保留重要的结构特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from enum import Enum
from collections import deque
import os
import time


class NormType(Enum):
    """
    归一化类型
    """
    BATCH = 'batch'
    INSTANCE = 'instance'
    NONE = 'none'


class ActivationType(Enum):
    """
    激活函数类型
    """
    RELU = 'relu'
    LEAKY_RELU = 'leaky_relu'
    TANH = 'tanh'
    SIGMOID = 'sigmoid'
    NONE = 'none'


def get_norm_layer(norm_type: NormType, num_features: int) -> nn.Module:
    """
    获取归一化层
    """
    if norm_type == NormType.BATCH:
        return nn.BatchNorm2d(num_features)
    elif norm_type == NormType.INSTANCE:
        return nn.InstanceNorm2d(num_features, affine=False)
    else:
        return nn.Identity()


def get_activation(activation_type: ActivationType) -> nn.Module:
    """
    获取激活函数
    """
    if activation_type == ActivationType.RELU:
        return nn.ReLU(inplace=True)
    elif activation_type == ActivationType.LEAKY_RELU:
        return nn.LeakyReLU(0.2, inplace=True)
    elif activation_type == ActivationType.TANH:
        return nn.Tanh()
    elif activation_type == ActivationType.SIGMOID:
        return nn.Sigmoid()
    else:
        return nn.Identity()


class ResidualBlock(nn.Module):
    """
    残差块
    """
    
    def __init__(self,
                 num_features: int,
                 norm_type: NormType = NormType.INSTANCE,
                 use_dropout: bool = False):
        """
        初始化残差块
        
        参数:
            num_features: 特征通道数
            norm_type: 归一化类型
            use_dropout: 是否使用dropout
        """
        super().__init__()
        
        layers = []
        
        # 第一个卷积块
        layers.append(nn.ReflectionPad2d(1))
        layers.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=0, bias=False))
        layers.append(get_norm_layer(norm_type, num_features))
        layers.append(nn.ReLU(inplace=True))
        
        # Dropout
        if use_dropout:
            layers.append(nn.Dropout(0.5))
            
        # 第二个卷积块
        layers.append(nn.ReflectionPad2d(1))
        layers.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=0, bias=False))
        layers.append(get_norm_layer(norm_type, num_features))
        
        self.block = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        return x + self.block(x)


class Generator(nn.Module):
    """
    CycleGAN生成器
    基于ResNet的生成器架构
    """
    
    def __init__(self,
                 input_channels: int = 1,
                 output_channels: int = 3,
                 num_features: int = 64,
                 num_res_blocks: int = 9,
                 norm_type: NormType = NormType.INSTANCE,
                 use_dropout: bool = False):
        """
        初始化生成器
        
        参数:
            input_channels: 输入通道数（NIR通常是1）
            output_channels: 输出通道数（可见光通常是3）
            num_features: 基础特征通道数
            num_res_blocks: 残差块数量
            norm_type: 归一化类型
            use_dropout: 是否使用dropout
        """
        super().__init__()
        
        # 初始卷积块
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, num_features, kernel_size=7, padding=0, bias=False),
            get_norm_layer(norm_type, num_features),
            nn.ReLU(inplace=True)
        ]
        
        # 下采样
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            layers.extend([
                nn.Conv2d(num_features * mult, num_features * mult * 2,
                         kernel_size=3, stride=2, padding=1, bias=False),
                get_norm_layer(norm_type, num_features * mult * 2),
                nn.ReLU(inplace=True)
            ])
            
        # 残差块
        mult = 2 ** n_downsampling
        for _ in range(num_res_blocks):
            layers.append(ResidualBlock(
                num_features * mult,
                norm_type=norm_type,
                use_dropout=use_dropout
            ))
            
        # 上采样
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            layers.extend([
                nn.ConvTranspose2d(num_features * mult, num_features * mult // 2,
                                   kernel_size=3, stride=2, padding=1,
                                   output_padding=1, bias=False),
                get_norm_layer(norm_type, num_features * mult // 2),
                nn.ReLU(inplace=True)
            ])
            
        # 输出层
        layers.extend([
            nn.ReflectionPad2d(3),
            nn.Conv2d(num_features, output_channels, kernel_size=7, padding=0),
            nn.Tanh()
        ])
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        return self.model(x)


class Discriminator(nn.Module):
    """
    CycleGAN判别器
    基于PatchGAN的判别器
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 num_features: int = 64,
                 num_layers: int = 3,
                 norm_type: NormType = NormType.INSTANCE):
        """
        初始化判别器
        
        参数:
            input_channels: 输入通道数
            num_features: 基础特征通道数
            num_layers: 判别器层数
            norm_type: 归一化类型
        """
        super().__init__()
        
        layers = [
            nn.Conv2d(input_channels, num_features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        nf_mult = 1
        nf_mult_prev = 1
        
        for n in range(1, num_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers.extend([
                nn.Conv2d(num_features * nf_mult_prev, num_features * nf_mult,
                         kernel_size=4, stride=2, padding=1, bias=False),
                get_norm_layer(norm_type, num_features * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** num_layers, 8)
        layers.extend([
            nn.Conv2d(num_features * nf_mult_prev, num_features * nf_mult,
                     kernel_size=4, stride=1, padding=1, bias=False),
            get_norm_layer(norm_type, num_features * nf_mult),
            nn.LeakyReLU(0.2, inplace=True)
        ])
        
        # 输出层
        layers.append(nn.Conv2d(num_features * nf_mult, 1, kernel_size=4, stride=1, padding=1))
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        return self.model(x)


class GANLoss(nn.Module):
    """
    GAN损失函数
    """
    
    def __init__(self,
                 gan_mode: str = 'lsgan',
                 target_real_label: float = 1.0,
                 target_fake_label: float = 0.0):
        """
        初始化GAN损失
        
        参数:
            gan_mode: GAN模式 ('lsgan', 'vanilla', 'wgangp')
            target_real_label: 真实标签值
            target_fake_label: 假标签值
        """
        super().__init__()
        
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        
        self.gan_mode = gan_mode
        
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode == 'wgangp':
            self.loss = None
        else:
            raise ValueError(f'不支持的GAN模式: {gan_mode}')
            
    def get_target_tensor(self,
                           prediction: torch.Tensor,
                           target_is_real: bool) -> torch.Tensor:
        """
        获取目标张量
        """
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)
        
    def __call__(self,
                 prediction: torch.Tensor,
                 target_is_real: bool) -> torch.Tensor:
        """
        计算损失
        """
        if self.gan_mode in ['lsgan', 'vanilla']:
            target_tensor = self.get_target_tensor(prediction, target_is_real)
            loss = self.loss(prediction, target_tensor)
        elif self.gan_mode == 'wgangp':
            if target_is_real:
                loss = -prediction.mean()
            else:
                loss = prediction.mean()
        else:
            loss = torch.tensor(0.0)
            
        return loss


class ImagePool:
    """
    图像缓冲池
    用于存储生成的图像，稳定训练
    """
    
    def __init__(self, pool_size: int = 50):
        """
        初始化图像缓冲池
        
        参数:
            pool_size: 缓冲池大小
        """
        self.pool_size = pool_size
        self.num_imgs = 0
        self.images: deque = deque(maxlen=pool_size)
        
    def query(self, images: torch.Tensor) -> torch.Tensor:
        """
        查询图像（从缓冲池中随机选择）
        
        参数:
            images: 输入图像批次
            
        返回:
            选择的图像
        """
        if self.pool_size == 0:
            return images
            
        return_images = []
        
        for image in images:
            image = torch.unsqueeze(image, 0)
            
            if self.num_imgs < self.pool_size:
                self.num_imgs += 1
                self.images.append(image)
                return_images.append(image)
            else:
                # 50%概率返回历史图像
                p = random.uniform(0, 1)
                if p > 0.5:
                    random_id = random.randint(0, self.pool_size - 1)
                    tmp = self.images[random_id].clone()
                    self.images[random_id] = image
                    return_images.append(tmp)
                else:
                    return_images.append(image)
                    
        return torch.cat(return_images, 0)


class NIRToVisibleCycleGAN:
    """
    NIR到可见光的CycleGAN模型
    整合所有组件
    """
    
    def __init__(self,
                 input_channels_nir: int = 1,
                 output_channels_visible: int = 3,
                 num_features: int = 64,
                 num_res_blocks: int = 9,
                 device: str = None):
        """
        初始化CycleGAN模型
        
        参数:
            input_channels_nir: NIR输入通道数
            output_channels_visible: 可见光输出通道数
            num_features: 基础特征通道数
            num_res_blocks: 残差块数量
            device: 计算设备
        """
        # 设备
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        # 生成器
        # G_NIR: NIR → Visible
        # G_Visible: Visible → NIR
        self.netG_NIR_to_Visible = Generator(
            input_channels=input_channels_nir,
            output_channels=output_channels_visible,
            num_features=num_features,
            num_res_blocks=num_res_blocks
        ).to(self.device)
        
        self.netG_Visible_to_NIR = Generator(
            input_channels=output_channels_visible,
            output_channels=input_channels_nir,
            num_features=num_features,
            num_res_blocks=num_res_blocks
        ).to(self.device)
        
        # 判别器
        # D_NIR: 判别NIR图像
        # D_Visible: 判别可见光图像
        self.netD_NIR = Discriminator(
            input_channels=input_channels_nir
        ).to(self.device)
        
        self.netD_Visible = Discriminator(
            input_channels=output_channels_visible
        ).to(self.device)
        
        # 损失函数
        self.criterionGAN = GANLoss(gan_mode='lsgan').to(self.device)
        self.criterionCycle = nn.L1Loss()
        self.criterionIdentity = nn.L1Loss()
        
        # 图像缓冲池
        self.fake_NIR_pool = ImagePool(pool_size=50)
        self.fake_Visible_pool = ImagePool(pool_size=50)
        
        # 优化器
        self.optimizer_G = torch.optim.Adam(
            list(self.netG_NIR_to_Visible.parameters()) +
            list(self.netG_Visible_to_NIR.parameters()),
            lr=0.0002,
            betas=(0.5, 0.999)
        )
        
        self.optimizer_D = torch.optim.Adam(
            list(self.netD_NIR.parameters()) +
            list(self.netD_Visible.parameters()),
            lr=0.0002,
            betas=(0.5, 0.999)
        )
        
        # 学习率调度器
        self.scheduler_G = None
        self.scheduler_D = None
        
        # 训练状态
        self.is_trained = False
        self.current_epoch = 0
        
        # 权重
        self.lambda_cycle = 10.0
        self.lambda_identity = 0.5
        
        print(f"[CycleGAN] 初始化完成，设备: {self.device}")
        
    def set_requires_grad(self, nets, requires_grad: bool = False):
        """
        设置网络的梯度计算状态
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
                    
    def forward(self,
                real_NIR: torch.Tensor,
                real_Visible: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播（用于推理）
        
        参数:
            real_NIR: 真实NIR图像
            real_Visible: 真实可见光图像
            
        返回:
            所有生成的图像
        """
        # NIR → Visible → NIR
        fake_Visible = self.netG_NIR_to_Visible(real_NIR)
        rec_NIR = self.netG_Visible_to_NIR(fake_Visible)
        
        # Visible → NIR → Visible
        fake_NIR = self.netG_Visible_to_NIR(real_Visible)
        rec_Visible = self.netG_NIR_to_Visible(fake_NIR)
        
        # 身份映射
        idt_Visible = self.netG_NIR_to_Visible(real_Visible)
        idt_NIR = self.netG_Visible_to_NIR(real_NIR)
        
        return {
            'fake_Visible': fake_Visible,
            'rec_NIR': rec_NIR,
            'fake_NIR': fake_NIR,
            'rec_Visible': rec_Visible,
            'idt_Visible': idt_Visible,
            'idt_NIR': idt_NIR
        }
        
    def translate_nir_to_visible(self,
                                  nir_image: torch.Tensor,
                                  preprocess: bool = True) -> torch.Tensor:
        """
        将NIR图像翻译为可见光图像（推理用）
        
        参数:
            nir_image: NIR图像（可以是torch.Tensor或numpy.ndarray）
            preprocess: 是否预处理
            
        返回:
            翻译后的可见光图像
        """
        # 评估模式
        self.netG_NIR_to_Visible.eval()
        
        with torch.no_grad():
            # 预处理
            if preprocess:
                # 假设输入是numpy数组，需要转换为tensor
                if isinstance(nir_image, np.ndarray):
                    # 确保是灰度图
                    if len(nir_image.shape) == 3:
                        nir_image = cv2.cvtColor(nir_image, cv2.COLOR_BGR2GRAY)
                    
                    # 归一化到 [-1, 1]
                    nir_tensor = torch.from_numpy(nir_image).float() / 255.0
                    nir_tensor = (nir_tensor - 0.5) / 0.5
                    
                    # 添加批次和通道维度
                    nir_tensor = nir_tensor.unsqueeze(0).unsqueeze(0)
                    nir_tensor = nir_tensor.to(self.device)
                else:
                    nir_tensor = nir_image.to(self.device)
            else:
                nir_tensor = nir_image.to(self.device)
                
            # 生成
            fake_Visible = self.netG_NIR_to_Visible(nir_tensor)
            
            # 后处理
            fake_Visible = fake_Visible * 0.5 + 0.5  # 从 [-1,1] 到 [0,1]
            fake_Visible = torch.clamp(fake_Visible, 0.0, 1.0)
            
        # 恢复训练模式
        self.netG_NIR_to_Visible.train()
        
        return fake_Visible
        
    def save_model(self, save_dir: str, epoch: int = None):
        """
        保存模型
        
        参数:
            save_dir: 保存目录
            epoch: 训练轮数
        """
        os.makedirs(save_dir, exist_ok=True)
        
        if epoch is None:
            epoch = self.current_epoch
            
        # 保存生成器
        torch.save(
            self.netG_NIR_to_Visible.state_dict(),
            os.path.join(save_dir, f'netG_NIR_to_Visible_epoch_{epoch}.pth')
        )
        torch.save(
            self.netG_Visible_to_NIR.state_dict(),
            os.path.join(save_dir, f'netG_Visible_to_NIR_epoch_{epoch}.pth')
        )
        
        # 保存判别器
        torch.save(
            self.netD_NIR.state_dict(),
            os.path.join(save_dir, f'netD_NIR_epoch_{epoch}.pth')
        )
        torch.save(
            self.netD_Visible.state_dict(),
            os.path.join(save_dir, f'netD_Visible_epoch_{epoch}.pth')
        )
        
        # 保存优化器状态
        torch.save(
            self.optimizer_G.state_dict(),
            os.path.join(save_dir, f'optimizer_G_epoch_{epoch}.pth')
        )
        torch.save(
            self.optimizer_D.state_dict(),
            os.path.join(save_dir, f'optimizer_D_epoch_{epoch}.pth')
        )
        
        print(f"[CycleGAN] 模型已保存到: {save_dir} (epoch {epoch})")
        
    def load_model(self,
                   load_dir: str,
                   epoch: int = None,
                   load_discriminators: bool = False):
        """
        加载模型
        
        参数:
            load_dir: 模型目录
            epoch: 轮数
            load_discriminators: 是否加载判别器
        """
        if epoch is None:
            # 查找最新的模型
            import glob
            model_files = glob.glob(os.path.join(load_dir, 'netG_NIR_to_Visible_epoch_*.pth'))
            if model_files:
                # 提取epoch号
                epochs = [int(f.split('_epoch_')[-1].split('.pth')[0]) for f in model_files]
                epoch = max(epochs)
            else:
                print("[CycleGAN] 未找到模型文件")
                return False
                
        print(f"[CycleGAN] 加载模型，epoch: {epoch}")
        
        # 加载生成器
        g_nir_path = os.path.join(load_dir, f'netG_NIR_to_Visible_epoch_{epoch}.pth')
        if os.path.exists(g_nir_path):
            self.netG_NIR_to_Visible.load_state_dict(
                torch.load(g_nir_path, map_location=self.device)
            )
            
        g_vis_path = os.path.join(load_dir, f'netG_Visible_to_NIR_epoch_{epoch}.pth')
        if os.path.exists(g_vis_path):
            self.netG_Visible_to_NIR.load_state_dict(
                torch.load(g_vis_path, map_location=self.device)
            )
            
        # 加载判别器（可选）
        if load_discriminators:
            d_nir_path = os.path.join(load_dir, f'netD_NIR_epoch_{epoch}.pth')
            if os.path.exists(d_nir_path):
                self.netD_NIR.load_state_dict(
                    torch.load(d_nir_path, map_location=self.device)
                )
                
            d_vis_path = os.path.join(load_dir, f'netD_Visible_epoch_{epoch}.pth')
            if os.path.exists(d_vis_path):
                self.netD_Visible.load_state_dict(
                    torch.load(d_vis_path, map_location=self.device)
                )
                
        self.is_trained = True
        self.current_epoch = epoch
        
        print("[CycleGAN] 模型加载完成")
        return True
        
    def set_eval_mode(self):
        """
        设置为评估模式
        """
        self.netG_NIR_to_Visible.eval()
        self.netG_Visible_to_NIR.eval()
        self.netD_NIR.eval()
        self.netD_Visible.eval()
        
    def set_train_mode(self):
        """
        设置为训练模式
        """
        self.netG_NIR_to_Visible.train()
        self.netG_Visible_to_NIR.train()
        self.netD_NIR.train()
        self.netD_Visible.train()


class LightweightNIRTranslator:
    """
    轻量级NIR翻译器
    没有预训练模型时的替代方案
    基于传统图像处理方法模拟可见光重建
    """
    
    def __init__(self,
                 device: str = None,
                 use_enhancement: bool = True):
        """
        初始化轻量级翻译器
        
        参数:
            device: 计算设备
            use_enhancement: 是否使用增强
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_enhancement = use_enhancement
        
        # 简单的CNN用于特征增强
        # 这不是真正的GAN，只是一个轻量级增强网络
        self._init_simple_network()
        
        print("[轻量级NIR翻译器] 初始化完成")
        
    def _init_simple_network(self):
        """
        初始化简单网络
        """
        # 简单的U-Net风格网络
        class SimpleUNet(nn.Module):
            def __init__(self):
                super().__init__()
                
                # 编码器
                self.enc1 = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True)
                )
                
                self.enc2 = nn.Sequential(
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64, 64, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True)
                )
                
                # 解码器
                self.dec2 = nn.Sequential(
                    nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
                    nn.ReLU(inplace=True)
                )
                
                self.dec1 = nn.Sequential(
                    nn.Conv2d(64, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, 3, kernel_size=3, padding=1),
                    nn.Sigmoid()
                )
                
            def forward(self, x):
                # 编码
                enc1 = self.enc1(x)
                enc2 = self.enc2(enc1)
                
                # 解码
                dec2 = self.dec2(enc2)
                
                # 跳过连接
                concat = torch.cat([dec2, enc1], dim=1)
                
                # 输出
                out = self.dec1(concat)
                
                return out
                
        self.network = SimpleUNet().to(self.device)
        self.is_trained = False  # 这个网络是随机的，需要训练
        
    def translate(self,
                  nir_gray: np.ndarray,
                  return_numpy: bool = True) -> Any:
        """
        翻译NIR图像
        
        参数:
            nir_gray: NIR灰度图像
            return_numpy: 是否返回numpy数组
            
        返回:
            翻译后的图像
        """
        h, w = nir_gray.shape
        
        # 方法1：基于颜色映射
        # 将NIR的亮度映射到RGB通道
        
        # 创建RGB图像
        result = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 归一化
        nir_normalized = nir_gray.astype(np.float32) / 255.0
        
        # NIR图像中：
        # - 血管区域：较亮（高辐射）
        # - 瞳孔：较暗（低辐射）
        # - 皮肤：中等亮度
        
        # 模拟可见光通道
        # 蓝色通道：降低对比度
        result[:, :, 0] = (nir_normalized * 0.6 * 255).astype(np.uint8)
        
        # 绿色通道：中等对比度
        result[:, :, 1] = (nir_normalized * 0.85 * 255).astype(np.uint8)
        
        # 红色通道：高对比度（NIR对红色敏感）
        # 增强对比度
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(nir_gray)
        result[:, :, 2] = enhanced
        
        # 可选：使用简单网络
        if self.use_enhancement:
            # 转换为tensor
            tensor = torch.from_numpy(nir_normalized).float().unsqueeze(0).unsqueeze(0)
            tensor = tensor.to(self.device)
            
            # 前向传播
            with torch.no_grad():
                enhanced_tensor = self.network(tensor)
                enhanced_np = (enhanced_tensor[0].cpu().numpy() * 255).astype(np.uint8)
                enhanced_np = np.transpose(enhanced_np, (1, 2, 0))
                
            # 融合
            result = cv2.addWeighted(result, 0.7, enhanced_np, 0.3, 0)
            
        if return_numpy:
            return result
        else:
            # 转换为tensor
            tensor = torch.from_numpy(result.astype(np.float32) / 255.0)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)
            return tensor
            
    def translate_batch(self,
                        nir_images: List[np.ndarray]) -> List[np.ndarray]:
        """
        批量翻译
        
        参数:
            nir_images: NIR图像列表
            
        返回:
            翻译后的图像列表
        """
        return [self.translate(img) for img in nir_images]


class NIRTranslationPipeline:
    """
    NIR翻译流水线
    整合所有翻译相关功能
    """
    
    def __init__(self,
                 model_dir: str = None,
                 use_gan: bool = True,
                 device: str = None):
        """
        初始化翻译流水线
        
        参数:
            model_dir: 模型目录
            use_gan: 是否使用GAN
            device: 计算设备
        """
        self.model_dir = model_dir
        self.use_gan = use_gan
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化模型
        self.gan_model = None
        self.lightweight_model = None
        
        if use_gan and model_dir and os.path.exists(model_dir):
            # 尝试加载GAN模型
            try:
                self.gan_model = NIRToVisibleCycleGAN(device=device)
                self.gan_model.load_model(model_dir)
                self.gan_model.set_eval_mode()
                print("[NIR翻译流水线] 使用GAN模型")
            except Exception as e:
                print(f"[NIR翻译流水线] GAN模型加载失败: {e}，使用轻量级替代方案")
                self.lightweight_model = LightweightNIRTranslator(device=device)
        else:
            # 使用轻量级模型
            self.lightweight_model = LightweightNIRTranslator(device=device)
            print("[NIR翻译流水线] 使用轻量级翻译器")
            
    def translate(self,
                  nir_image: np.ndarray,
                  preprocess: bool = True) -> np.ndarray:
        """
        翻译NIR图像
        
        参数:
            nir_image: NIR图像
            preprocess: 是否预处理
            
        返回:
            翻译后的可见光图像
        """
        if self.gan_model and self.gan_model.is_trained:
            # 使用GAN
            result_tensor = self.gan_model.translate_nir_to_visible(
                nir_image, preprocess=preprocess
            )
            
            # 转换为numpy
            result_np = (result_tensor[0].cpu().numpy() * 255).astype(np.uint8)
            result_np = np.transpose(result_np, (1, 2, 0))
            
            return result_np
        else:
            # 使用轻量级模型
            return self.lightweight_model.translate(nir_image)
            
    def is_gan_available(self) -> bool:
        """
        检查GAN模型是否可用
        
        返回:
            是否可用
        """
        return self.gan_model is not None and self.gan_model.is_trained
        
    def get_model_info(self) -> Dict:
        """
        获取模型信息
        
        返回:
            信息字典
        """
        return {
            'using_gan': self.is_gan_available(),
            'model_dir': self.model_dir,
            'device': self.device,
            'gan_trained': self.gan_model.is_trained if self.gan_model else False,
            'lightweight_available': self.lightweight_model is not None
        }


# 导入cv2和numpy（放在文件末尾避免循环导入问题）
import cv2
import random
