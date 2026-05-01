"""
模型量化加速模块
Model Quantization and Acceleration Module

支持：
1. ONNX导出与ONNX Runtime推理
2. TensorRT量化加速
3. 华为昇腾适配
4. 地平线J5适配
5. 模型性能基准测试

目标：车规级环境下达到30FPS实时性
"""

import os
import sys
import time
import json
import warnings
from typing import Dict, Optional, Tuple, List, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import numpy as np

# 尝试导入PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Some features may be limited.")

# 尝试导入ONNX
try:
    import onnx
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    warnings.warn("ONNX not available. ONNX export will be disabled.")

# 尝试导入ONNX Runtime
try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False
    warnings.warn("ONNX Runtime not available. ONNX inference will be disabled.")

# 尝试导入TensorRT
try:
    import tensorrt as trt
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    warnings.warn("TensorRT not available. TensorRT inference will be disabled.")


class HardwarePlatform(Enum):
    """
    硬件平台枚举
    """
    CPU = 'cpu'
    CUDA = 'cuda'
    ONNX_CPU = 'onnx_cpu'
    ONNX_CUDA = 'onnx_cuda'
    TENSORRT = 'tensorrt'
    ASCEND = 'ascend'        # 华为昇腾
    HORIZON = 'horizon'      # 地平线J5
    AUTO = 'auto'


class QuantizationMode(Enum):
    """
    量化模式
    """
    FP32 = 'fp32'          # 单精度浮点
    FP16 = 'fp16'          # 半精度浮点
    INT8 = 'int8'          # 8位整数
    INT8_QAT = 'int8_qat'  # 量化感知训练


@dataclass
class InferenceResult:
    """
    推理结果
    """
    outputs: Any = None
    inference_time_ms: float = 0.0
    fps: float = 0.0
    platform: HardwarePlatform = HardwarePlatform.CPU
    quantization: QuantizationMode = QuantizationMode.FP32


@dataclass
class BenchmarkResult:
    """
    基准测试结果
    """
    platform: HardwarePlatform = HardwarePlatform.CPU
    quantization: QuantizationMode = QuantizationMode.FP32
    avg_inference_ms: float = 0.0
    min_inference_ms: float = 0.0
    max_inference_ms: float = 0.0
    std_inference_ms: float = 0.0
    fps: float = 0.0
    model_size_mb: float = 0.0
    meets_requirement: bool = False  # 是否达到30FPS要求


class ModelQuantizer:
    """
    模型量化器
    支持ONNX导出、TensorRT量化、昇腾适配
    """
    
    def __init__(self,
                 model: Optional[nn.Module] = None,
                 model_path: Optional[str] = None,
                 device: str = 'cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu'):
        """
        初始化量化器
        
        参数:
            model: PyTorch模型
            model_path: 模型路径
            device: 计算设备
        """
        self.model = model
        self.model_path = model_path
        self.device = device
        
        # 加载模型
        if model is None and model_path is not None and TORCH_AVAILABLE:
            try:
                self.model = torch.load(model_path, map_location=device)
                if isinstance(self.model, dict) and 'model_state_dict' in self.model:
                    # 需要重新创建模型结构
                    warnings.warn("Model checkpoint contains state_dict only. Need model instance.")
                    self.model = None
            except Exception as e:
                warnings.warn(f"Failed to load model: {e}")
                
        # 性能统计
        self._inference_times: deque = deque(maxlen=1000)
        
        print(f"[模型量化器] 初始化完成")
        print(f"[模型量化器] 设备: {device}")
        print(f"[模型量化器] PyTorch可用: {TORCH_AVAILABLE}")
        print(f"[模型量化器] ONNX可用: {ONNX_AVAILABLE}")
        print(f"[模型量化器] ONNX Runtime可用: {ONNXRUNTIME_AVAILABLE}")
        print(f"[模型量化器] TensorRT可用: {TRT_AVAILABLE}")
        
    def export_to_onnx(self,
                        output_path: str,
                        input_shape: Tuple[int, ...] = (1, 1, 64, 64),
                        input_names: List[str] = None,
                        output_names: List[str] = None,
                        dynamic_axes: Dict[str, Dict[int, str]] = None,
                        opset_version: int = 11,
                        simplify: bool = True) -> str:
        """
        导出PyTorch模型为ONNX格式
        
        参数:
            output_path: 输出ONNX文件路径
            input_shape: 输入张量形状
            input_names: 输入名称列表
            output_names: 输出名称列表
            dynamic_axes: 动态轴定义（用于批量推理）
            opset_version: ONNX算子集版本
            simplify: 是否简化ONNX模型
            
        返回:
            ONNX文件路径
        """
        if not TORCH_AVAILABLE or not ONNX_AVAILABLE:
            raise RuntimeError("PyTorch or ONNX not available")
            
        if self.model is None:
            raise ValueError("No model provided")
            
        # 设置默认值
        if input_names is None:
            input_names = ['input']
            
        if output_names is None:
            output_names = ['output']
            
        # 默认动态轴（支持动态批量大小）
        if dynamic_axes is None:
            dynamic_axes = {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
            
        # 创建示例输入
        dummy_input = torch.randn(*input_shape, device=self.device)
        
        # 设置模型为评估模式
        self.model.eval()
        self.model.to(self.device)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 导出ONNX
        print(f"[模型量化器] 导出ONNX模型到: {output_path}")
        
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            verbose=False
        )
        
        # 验证ONNX模型
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f"[模型量化器] ONNX模型验证通过")
        
        # 简化ONNX模型（可选）
        if simplify:
            try:
                import onnxsim
                simplified_model, check = onnxsim.simplify(onnx_model)
                if check:
                    onnx.save(simplified_model, output_path)
                    print(f"[模型量化器] ONNX模型简化完成")
                else:
                    print(f"[模型量化器] 警告: ONNX简化检查失败，使用原始模型")
            except ImportError:
                print(f"[模型量化器] 警告: onnxsim未安装，跳过简化步骤")
                
        # 打印模型信息
        model_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[模型量化器] ONNX模型大小: {model_size:.2f} MB")
        
        return output_path
        
    def quantize_tensorrt(self,
                           onnx_path: str,
                           output_path: str,
                           quantization_mode: QuantizationMode = QuantizationMode.FP16,
                           calibration_data: Optional[List[np.ndarray]] = None,
                           max_workspace_size: int = 1 << 30,  # 1GB
                           min_shapes: Dict[str, Tuple[int, ...]] = None,
                           opt_shapes: Dict[str, Tuple[int, ...]] = None,
                           max_shapes: Dict[str, Tuple[int, ...]] = None) -> str:
        """
        使用TensorRT量化ONNX模型
        
        参数:
            onnx_path: 输入ONNX模型路径
            output_path: 输出TensorRT引擎路径
            quantization_mode: 量化模式
            calibration_data: INT8量化所需的校准数据
            max_workspace_size: 最大工作空间大小
            min_shapes: 最小输入形状
            opt_shapes: 最优输入形状
            max_shapes: 最大输入形状
            
        返回:
            TensorRT引擎路径
        """
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available")
            
        print(f"[模型量化器] TensorRT量化模式: {quantization_mode.value}")
        print(f"[模型量化器] 输入: {onnx_path}")
        print(f"[模型量化器] 输出: {output_path}")
        
        # 创建TensorRT记录器
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # 创建构建器和网络
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # 解析ONNX模型
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    print(f"[模型量化器] ONNX解析错误: {parser.get_error(error)}")
                raise RuntimeError("Failed to parse ONNX model")
                
        # 创建配置
        config = builder.create_builder_config()
        config.max_workspace_size = max_workspace_size
        
        # 设置精度
        if quantization_mode == QuantizationMode.FP16:
            config.set_flag(trt.BuilderFlag.FP16)
            print(f"[模型量化器] 启用FP16精度")
            
        elif quantization_mode == QuantizationMode.INT8:
            config.set_flag(trt.BuilderFlag.INT8)
            print(f"[模型量化器] 启用INT8量化")
            
            # 需要校准数据
            if calibration_data is None:
                warnings.warn("INT8 quantization requires calibration data. Using default calibrator.")
            else:
                # 创建校准器
                class SimpleCalibrator(trt.IInt8EntropyCalibrator2):
                    def __init__(self, data):
                        super().__init__()
                        self.data = data
                        self.current_idx = 0
                        self.device_input = None
                        
                    def get_batch_size(self):
                        return 1
                        
                    def get_batch(self, names):
                        if self.current_idx >= len(self.data):
                            return None
                            
                        batch = self.data[self.current_idx]
                        self.current_idx += 1
                        
                        if self.device_input is None:
                            self.device_input = cuda.mem_alloc(batch.nbytes)
                            
                        cuda.memcpy_htod(self.device_input, batch)
                        return [int(self.device_input)]
                        
                    def read_calibration_cache(self):
                        return None
                        
                    def write_calibration_cache(self, cache):
                        pass
                        
                config.int8_calibrator = SimpleCalibrator(calibration_data)
                
        # 设置优化配置文件（动态形状）
        if min_shapes and opt_shapes and max_shapes:
            profile = builder.create_optimization_profile()
            for input_name in min_shapes:
                profile.set_shape(
                    input_name,
                    min_shapes[input_name],
                    opt_shapes[input_name],
                    max_shapes[input_name]
                )
            config.add_optimization_profile(profile)
            print(f"[模型量化器] 添加优化配置文件")
            
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 构建引擎
        print(f"[模型量化器] 开始构建TensorRT引擎...")
        engine = builder.build_engine(network, config)
        
        if engine is None:
            raise RuntimeError("Failed to build TensorRT engine")
            
        # 序列化引擎
        with open(output_path, 'wb') as f:
            f.write(engine.serialize())
            
        # 打印引擎信息
        engine_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[模型量化器] TensorRT引擎构建完成")
        print(f"[模型量化器] 引擎大小: {engine_size:.2f} MB")
        
        return output_path
        
    def export_for_ascend(self,
                           output_path: str,
                           input_shape: Tuple[int, ...] = (1, 1, 64, 64),
                           simplify: bool = True) -> str:
        """
        导出为华为昇腾兼容格式
        首先导出为ONNX，然后转换为昇腾OM格式
        
        参数:
            output_path: 输出路径
            input_shape: 输入形状
            simplify: 是否简化
            
        返回:
            输出模型路径
        """
        # 华为昇腾需要特定版本的ONNX
        print(f"[模型量化器] 导出华为昇腾兼容模型")
        
        # 首先导出ONNX (使用opset 11，昇腾兼容性最好)
        onnx_path = output_path if output_path.endswith('.onnx') else output_path + '.onnx'
        
        onnx_path = self.export_to_onnx(
            onnx_path,
            input_shape=input_shape,
            opset_version=11,
            simplify=simplify
        )
        
        print(f"[模型量化器] 昇腾ONNX模型已导出: {onnx_path}")
        print(f"[模型量化器] 下一步: 使用ATC工具转换为OM格式")
        print(f"[模型量化器] 示例命令: ")
        print(f"[模型量化器]   atc --model={onnx_path} --framework=5 --output={output_path}")
        print(f"[模型量化器]   --input_format=NCHW --input_shape=\"input:{input_shape}\"")
        
        return onnx_path
        
    def export_for_horizon(self,
                            output_path: str,
                            input_shape: Tuple[int, ...] = (1, 1, 64, 64)) -> str:
        """
        导出为地平线J5兼容格式
        
        参数:
            output_path: 输出路径
            input_shape: 输入形状
            
        返回:
            输出模型路径
        """
        print(f"[模型量化器] 导出地平线J5兼容模型")
        
        # 地平线通常需要ONNX格式
        onnx_path = output_path if output_path.endswith('.onnx') else output_path + '.onnx'
        
        # 地平线推荐opset 9或11
        onnx_path = self.export_to_onnx(
            onnx_path,
            input_shape=input_shape,
            opset_version=11
        )
        
        print(f"[模型量化器] 地平线ONNX模型已导出: {onnx_path}")
        print(f"[模型量化器] 下一步: 使用地平线工具链转换为BIN格式")
        print(f"[模型量化器] 示例: 使用hb_mapper或hb_tool转换")
        
        return onnx_path


class ONNXInferenceEngine:
    """
    ONNX Runtime推理引擎
    """
    
    def __init__(self,
                 model_path: str,
                 providers: Optional[List[str]] = None,
                 intra_op_num_threads: int = 4,
                 inter_op_num_threads: int = 1):
        """
        初始化ONNX推理引擎
        
        参数:
            model_path: ONNX模型路径
            providers: 运行时提供者列表
            intra_op_num_threads: 算子内线程数
            inter_op_num_threads: 算子间线程数
        """
        if not ONNXRUNTIME_AVAILABLE:
            raise RuntimeError("ONNX Runtime not available")
            
        self.model_path = model_path
        
        # 设置默认provider
        if providers is None:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if ort.get_device() == 'GPU' else ['CPUExecutionProvider']
            
        # 会话选项
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_op_num_threads
        sess_options.inter_op_num_threads = inter_op_num_threads
        
        # 创建会话
        print(f"[ONNX推理引擎] 加载模型: {model_path}")
        print(f"[ONNX推理引擎] Providers: {providers}")
        
        try:
            self.session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=providers
            )
        except Exception as e:
            # 回退到CPU
            print(f"[ONNX推理引擎] GPU provider失败，回退到CPU: {e}")
            self.session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=['CPUExecutionProvider']
            )
            
        # 获取输入输出信息
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"[ONNX推理引擎] 初始化完成")
        print(f"[ONNX推理引擎] 输入名称: {self.input_name}")
        print(f"[ONNX推理引擎] 输出名称: {self.output_name}")
        
    def infer(self,
              input_data: Union[np.ndarray, torch.Tensor],
              input_name: Optional[str] = None) -> Tuple[np.ndarray, float]:
        """
        执行推理
        
        参数:
            input_data: 输入数据
            input_name: 输入名称（可选）
            
        返回:
            (输出数据, 推理时间毫秒)
        """
        # 转换为numpy
        if isinstance(input_data, torch.Tensor):
            input_data = input_data.cpu().numpy()
            
        # 准备输入
        name = input_name if input_name else self.input_name
        inputs = {name: input_data}
        
        # 执行推理计时
        start_time = time.time()
        outputs = self.session.run(None, inputs)
        inference_time = (time.time() - start_time) * 1000
        
        return outputs[0] if len(outputs) == 1 else outputs, inference_time
        
    def __call__(self, input_data: Union[np.ndarray, torch.Tensor]) -> Tuple[np.ndarray, float]:
        return self.infer(input_data)


class TensorRTInferenceEngine:
    """
    TensorRT推理引擎
    """
    
    def __init__(self, engine_path: str):
        """
        初始化TensorRT推理引擎
        
        参数:
            engine_path: TensorRT引擎路径
        """
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available")
            
        # 尝试导入pycuda
        try:
            import pycuda.autoinit
            import pycuda.driver as cuda
            self.pycuda_available = True
        except ImportError:
            self.pycuda_available = False
            warnings.warn("PyCUDA not available. TensorRT inference may be limited.")
            
        self.engine_path = engine_path
        self.TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # 加载引擎
        print(f"[TensorRT推理引擎] 加载引擎: {engine_path}")
        
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
            
        self.runtime = trt.Runtime(self.TRT_LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()
        
        # 分配缓冲区
        self._allocate_buffers()
        
        print(f"[TensorRT推理引擎] 初始化完成")
        
    def _allocate_buffers(self):
        """
        分配输入输出缓冲区
        """
        self.inputs = []
        self.outputs = []
        self.bindings = []
        
        if not self.pycuda_available:
            return
            
        import pycuda.driver as cuda
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            
            # 分配主机和设备缓冲区
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            # 记录绑定索引
            self.bindings.append(int(device_mem))
            
            # 区分输入输出
            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})
                
    def infer(self, input_data: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        执行推理
        
        参数:
            input_data: 输入数据
            
        返回:
            (输出数据, 推理时间毫秒)
        """
        if not self.pycuda_available:
            raise RuntimeError("PyCUDA not available")
            
        import pycuda.driver as cuda
        
        # 复制输入到设备
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        
        # 计时
        start_time = time.time()
        
        # 传输输入
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], None)
        
        # 执行推理
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=None)
        
        # 传输输出
        for output in self.outputs:
            cuda.memcpy_dtoh_async(output['host'], output['device'], None)
            
        # 等待完成
        cuda.Context.synchronize()
        
        inference_time = (time.time() - start_time) * 1000
        
        # 收集输出
        outputs = [output['host'] for output in self.outputs]
        
        return outputs[0] if len(outputs) == 1 else outputs, inference_time
        
    def __call__(self, input_data: np.ndarray) -> Tuple[np.ndarray, float]:
        return self.infer(input_data)


class ModelBenchmarker:
    """
    模型基准测试器
    测试不同硬件平台和量化模式的性能
    """
    
    TARGET_FPS = 30.0  # 目标帧率
    TARGET_INFERENCE_MS = 1000.0 / TARGET_FPS  # 约33.33ms
    
    def __init__(self,
                 model_path: str,
                 input_shape: Tuple[int, ...] = (1, 1, 64, 64)):
        """
        初始化基准测试器
        
        参数:
            model_path: 模型路径
            input_shape: 输入形状
        """
        self.model_path = model_path
        self.input_shape = input_shape
        
        # 生成测试数据
        self.dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        print(f"[模型基准测试器] 初始化完成")
        print(f"[模型基准测试器] 模型: {model_path}")
        print(f"[模型基准测试器] 输入形状: {input_shape}")
        print(f"[模型基准测试器] 目标帧率: {self.TARGET_FPS} FPS")
        print(f"[模型基准测试器] 目标推理时间: {self.TARGET_INFERENCE_MS:.2f} ms")
        
    def benchmark_onnx_cpu(self,
                            num_warmups: int = 10,
                            num_runs: int = 100,
                            num_threads: int = 4) -> BenchmarkResult:
        """
        基准测试ONNX CPU
        
        参数:
            num_warmups: 预热次数
            num_runs: 测试次数
            num_threads: 线程数
            
        返回:
            基准测试结果
        """
        if not ONNXRUNTIME_AVAILABLE:
            print(f"[模型基准测试器] ONNX Runtime不可用，跳过测试")
            return BenchmarkResult()
            
        print(f"\n[模型基准测试器] 测试 ONNX CPU (threads={num_threads})")
        
        try:
            engine = ONNXInferenceEngine(
                self.model_path,
                providers=['CPUExecutionProvider'],
                intra_op_num_threads=num_threads
            )
            
            # 预热
            print(f"[模型基准测试器] 预热 {num_warmups} 次...")
            for _ in range(num_warmups):
                engine.infer(self.dummy_input)
                
            # 正式测试
            print(f"[模型基准测试器] 正式测试 {num_runs} 次...")
            inference_times = []
            
            for i in range(num_runs):
                output, inference_time = engine.infer(self.dummy_input)
                inference_times.append(inference_time)
                
            # 计算统计
            times = np.array(inference_times)
            
            result = BenchmarkResult(
                platform=HardwarePlatform.ONNX_CPU,
                quantization=QuantizationMode.FP32,
                avg_inference_ms=float(np.mean(times)),
                min_inference_ms=float(np.min(times)),
                max_inference_ms=float(np.max(times)),
                std_inference_ms=float(np.std(times)),
                fps=1000.0 / float(np.mean(times)),
                model_size_mb=os.path.getsize(self.model_path) / (1024 * 1024),
                meets_requirement=float(np.mean(times)) <= self.TARGET_INFERENCE_MS
            )
            
            self._print_result(result)
            return result
            
        except Exception as e:
            print(f"[模型基准测试器] 测试失败: {e}")
            return BenchmarkResult()
            
    def benchmark_onnx_cuda(self,
                              num_warmups: int = 10,
                              num_runs: int = 100) -> BenchmarkResult:
        """
        基准测试ONNX CUDA
        """
        if not ONNXRUNTIME_AVAILABLE:
            print(f"[模型基准测试器] ONNX Runtime不可用，跳过测试")
            return BenchmarkResult()
            
        print(f"\n[模型基准测试器] 测试 ONNX CUDA")
        
        try:
            engine = ONNXInferenceEngine(
                self.model_path,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            
            # 预热
            for _ in range(num_warmups):
                engine.infer(self.dummy_input)
                
            # 正式测试
            inference_times = []
            for _ in range(num_runs):
                output, inference_time = engine.infer(self.dummy_input)
                inference_times.append(inference_time)
                
            times = np.array(inference_times)
            
            result = BenchmarkResult(
                platform=HardwarePlatform.ONNX_CUDA,
                quantization=QuantizationMode.FP32,
                avg_inference_ms=float(np.mean(times)),
                min_inference_ms=float(np.min(times)),
                max_inference_ms=float(np.max(times)),
                std_inference_ms=float(np.std(times)),
                fps=1000.0 / float(np.mean(times)),
                model_size_mb=os.path.getsize(self.model_path) / (1024 * 1024),
                meets_requirement=float(np.mean(times)) <= self.TARGET_INFERENCE_MS
            )
            
            self._print_result(result)
            return result
            
        except Exception as e:
            print(f"[模型基准测试器] 测试失败: {e}")
            return BenchmarkResult()
            
    def benchmark_tensorrt(self,
                            engine_path: str,
                            num_warmups: int = 10,
                            num_runs: int = 100) -> BenchmarkResult:
        """
        基准测试TensorRT
        """
        if not TRT_AVAILABLE:
            print(f"[模型基准测试器] TensorRT不可用，跳过测试")
            return BenchmarkResult()
            
        print(f"\n[模型基准测试器] 测试 TensorRT")
        
        try:
            engine = TensorRTInferenceEngine(engine_path)
            
            # 预热
            for _ in range(num_warmups):
                engine.infer(self.dummy_input)
                
            # 正式测试
            inference_times = []
            for _ in range(num_runs):
                output, inference_time = engine.infer(self.dummy_input)
                inference_times.append(inference_time)
                
            times = np.array(inference_times)
            
            result = BenchmarkResult(
                platform=HardwarePlatform.TENSORRT,
                quantization=QuantizationMode.FP16,
                avg_inference_ms=float(np.mean(times)),
                min_inference_ms=float(np.min(times)),
                max_inference_ms=float(np.max(times)),
                std_inference_ms=float(np.std(times)),
                fps=1000.0 / float(np.mean(times)),
                model_size_mb=os.path.getsize(engine_path) / (1024 * 1024),
                meets_requirement=float(np.mean(times)) <= self.TARGET_INFERENCE_MS
            )
            
            self._print_result(result)
            return result
            
        except Exception as e:
            print(f"[模型基准测试器] 测试失败: {e}")
            return BenchmarkResult()
            
    def _print_result(self, result: BenchmarkResult):
        """
        打印基准测试结果
        """
        print(f"\n{'='*60}")
        print(f"基准测试结果 - {result.platform.value} ({result.quantization.value})")
        print(f"{'='*60}")
        print(f"平均推理时间: {result.avg_inference_ms:.2f} ms")
        print(f"最小推理时间: {result.min_inference_ms:.2f} ms")
        print(f"最大推理时间: {result.max_inference_ms:.2f} ms")
        print(f"标准差: {result.std_inference_ms:.2f} ms")
        print(f"帧率: {result.fps:.2f} FPS")
        print(f"模型大小: {result.model_size_mb:.2f} MB")
        print(f"{'='*60}")
        
        if result.meets_requirement:
            print(f"✅ 达到目标帧率 ({self.TARGET_FPS} FPS)")
        else:
            print(f"❌ 未达到目标帧率 ({self.TARGET_FPS} FPS)")
            print(f"   需要: {self.TARGET_INFERENCE_MS:.2f} ms")
            print(f"   当前: {result.avg_inference_ms:.2f} ms")
        print(f"{'='*60}")
        
    def run_all_benchmarks(self,
                            onnx_path: str = None,
                            trt_engine_path: str = None) -> Dict[str, BenchmarkResult]:
        """
        运行所有可用的基准测试
        
        参数:
            onnx_path: ONNX模型路径
            trt_engine_path: TensorRT引擎路径
            
        返回:
            基准测试结果字典
        """
        results = {}
        
        model_path = onnx_path if onnx_path else self.model_path
        
        # ONNX CPU
        if ONNXRUNTIME_AVAILABLE:
            results['onnx_cpu'] = self.benchmark_onnx_cpu()
            
            # 如果有GPU，测试CUDA
            if ort.get_device() == 'GPU':
                results['onnx_cuda'] = self.benchmark_onnx_cuda()
                
        # TensorRT
        if TRT_AVAILABLE and trt_engine_path:
            results['tensorrt'] = self.benchmark_tensorrt(trt_engine_path)
            
        return results


class UnifiedInferenceEngine:
    """
    统一推理引擎
    自动选择最优硬件平台和推理后端
    """
    
    def __init__(self,
                 model_path: str,
                 hardware: HardwarePlatform = HardwarePlatform.AUTO,
                 quantization: QuantizationMode = QuantizationMode.FP32,
                 num_threads: int = 4):
        """
        初始化统一推理引擎
        
        参数:
            model_path: 模型路径
            hardware: 硬件平台
            quantization: 量化模式
            num_threads: CPU线程数
        """
        self.model_path = model_path
        self.hardware = hardware
        self.quantization = quantization
        self.num_threads = num_threads
        
        # 性能统计
        self._inference_times: deque = deque(maxlen=1000)
        self._total_inferences = 0
        
        # 自动选择硬件
        if hardware == HardwarePlatform.AUTO:
            self._engine = self._auto_select_engine()
        else:
            self._engine = self._create_engine(hardware)
            
        print(f"[统一推理引擎] 初始化完成")
        print(f"[统一推理引擎] 硬件平台: {self.hardware.value}")
        print(f"[统一推理引擎] 量化模式: {self.quantization.value}")
        
    def _auto_select_engine(self) -> object:
        """
        自动选择最优引擎
        """
        print(f"[统一推理引擎] 自动选择最优硬件...")
        
        # 优先级: TensorRT > ONNX CUDA > ONNX CPU
        
        # 1. 尝试TensorRT
        if TRT_AVAILABLE and self.model_path.endswith('.engine'):
            self.hardware = HardwarePlatform.TENSORRT
            print(f"[统一推理引擎] 选择 TensorRT")
            return self._create_engine(HardwarePlatform.TENSORRT)
            
        # 2. 尝试ONNX CUDA
        if ONNXRUNTIME_AVAILABLE:
            try:
                # 检查CUDA是否可用
                if ort.get_device() == 'GPU':
                    self.hardware = HardwarePlatform.ONNX_CUDA
                    print(f"[统一推理引擎] 选择 ONNX CUDA")
                    return self._create_engine(HardwarePlatform.ONNX_CUDA)
            except:
                pass
                
        # 3. 回退到ONNX CPU
        if ONNXRUNTIME_AVAILABLE:
            self.hardware = HardwarePlatform.ONNX_CPU
            print(f"[统一推理引擎] 选择 ONNX CPU")
            return self._create_engine(HardwarePlatform.ONNX_CPU)
            
        raise RuntimeError("No inference engine available")
        
    def _create_engine(self, hardware: HardwarePlatform) -> object:
        """
        创建指定的推理引擎
        """
        if hardware == HardwarePlatform.ONNX_CPU:
            return ONNXInferenceEngine(
                self.model_path,
                providers=['CPUExecutionProvider'],
                intra_op_num_threads=self.num_threads
            )
            
        elif hardware == HardwarePlatform.ONNX_CUDA:
            return ONNXInferenceEngine(
                self.model_path,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            
        elif hardware == HardwarePlatform.TENSORRT:
            return TensorRTInferenceEngine(self.model_path)
            
        else:
            raise ValueError(f"Unsupported hardware: {hardware}")
            
    def infer(self,
              input_data: Union[np.ndarray, torch.Tensor]) -> Tuple[Any, float]:
        """
        执行推理
        
        参数:
            input_data: 输入数据
            
        返回:
            (输出, 推理时间毫秒)
        """
        start_time = time.time()
        
        # 执行推理
        output, inference_time = self._engine.infer(input_data)
        
        # 统计
        self._inference_times.append(inference_time)
        self._total_inferences += 1
        
        return output, inference_time
        
    def __call__(self, input_data: Union[np.ndarray, torch.Tensor]) -> Tuple[Any, float]:
        return self.infer(input_data)
        
    def get_stats(self) -> Dict:
        """
        获取推理统计
        
        返回:
            统计字典
        """
        if len(self._inference_times) == 0:
            return {
                'total_inferences': 0,
                'platform': self.hardware.value,
                'quantization': self.quantization.value
            }
            
        times = np.array(list(self._inference_times))
        
        return {
            'total_inferences': self._total_inferences,
            'avg_inference_ms': float(np.mean(times)),
            'min_inference_ms': float(np.min(times)),
            'max_inference_ms': float(np.max(times)),
            'std_inference_ms': float(np.std(times)),
            'fps': 1000.0 / float(np.mean(times)),
            'platform': self.hardware.value,
            'quantization': self.quantization.value
        }


# 便捷函数
def optimize_model_for_deployment(model: nn.Module,
                                     output_dir: str,
                                     model_name: str,
                                     input_shape: Tuple[int, ...] = (1, 1, 64, 64),
                                     platforms: List[HardwarePlatform] = None,
                                     quantizations: List[QuantizationMode] = None) -> Dict[str, str]:
    """
    优化模型用于部署（导出多种格式）
    
    参数:
        model: PyTorch模型
        output_dir: 输出目录
        model_name: 模型名称
        input_shape: 输入形状
        platforms: 目标平台列表
        quantizations: 量化模式列表
        
    返回:
        导出文件路径字典
    """
    if platforms is None:
        platforms = [HardwarePlatform.ONNX_CPU, HardwarePlatform.ONNX_CUDA]
        
    if quantizations is None:
        quantizations = [QuantizationMode.FP32, QuantizationMode.FP16]
        
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # 创建量化器
    quantizer = ModelQuantizer(model=model)
    
    # 导出ONNX
    onnx_path = os.path.join(output_dir, f"{model_name}.onnx")
    quantizer.export_to_onnx(
        onnx_path,
        input_shape=input_shape
    )
    results['onnx'] = onnx_path
    
    # 如果有TensorRT，导出FP16引擎
    if TRT_AVAILABLE and QuantizationMode.FP16 in quantizations:
        trt_path = os.path.join(output_dir, f"{model_name}_fp16.engine")
        try:
            quantizer.quantize_tensorrt(
                onnx_path,
                trt_path,
                quantization_mode=QuantizationMode.FP16
            )
            results['tensorrt_fp16'] = trt_path
        except Exception as e:
            print(f"警告: TensorRT FP16导出失败: {e}")
            
    # 导出昇腾兼容格式
    ascend_path = os.path.join(output_dir, f"{model_name}_ascend.onnx")
    quantizer.export_for_ascend(
        ascend_path,
        input_shape=input_shape
    )
    results['ascend_onnx'] = ascend_path
    
    # 导出地平线兼容格式
    horizon_path = os.path.join(output_dir, f"{model_name}_horizon.onnx")
    quantizer.export_for_horizon(
        horizon_path,
        input_shape=input_shape
    )
    results['horizon_onnx'] = horizon_path
    
    print(f"\n{'='*60}")
    print(f"模型导出完成")
    print(f"{'='*60}")
    for name, path in results.items():
        print(f"{name}: {path}")
    print(f"{'='*60}")
    
    return results
