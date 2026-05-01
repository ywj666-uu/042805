"""
混合推理+资源动态调度模块
Hybrid Inference + Dynamic Resource Scheduling Module

增强版的HorizonTengineEngine，包含：
1. 混合设备调度：非J5环境时自动卸载至CUDA/OpenVINO/TensorRT/ONNX Runtime
2. 多实例并发池：线程池管理多路推理任务
3. 双流摄像头模拟：红外/可见光同时输入场景

目标：从"实验室玩具"变成"工业级产线工具"
"""

import os
import sys
import time
import json
import threading
import warnings
import queue
from typing import Dict, Optional, Tuple, List, Any, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future
from threading import Lock, RLock
import numpy as np

# 尝试导入各种推理后端
BACKEND_STATUS = {}

# 1. 地平线Tengine
try:
    import tengine
    from tengine import tg
    BACKEND_STATUS['tengine'] = True
    print(f"[混合推理] Tengine可用: {tengine.__version__}")
except ImportError:
    BACKEND_STATUS['tengine'] = False

# 2. ONNX Runtime
try:
    import onnxruntime as ort
    BACKEND_STATUS['onnxruntime'] = True
    print(f"[混合推理] ONNX Runtime可用: {ort.__version__}")
except ImportError:
    BACKEND_STATUS['onnxruntime'] = False

# 3. TensorRT
try:
    import tensorrt as trt
    BACKEND_STATUS['tensorrt'] = True
    print(f"[混合推理] TensorRT可用: {trt.__version__}")
except ImportError:
    BACKEND_STATUS['tensorrt'] = False

# 4. PyTorch (CUDA)
try:
    import torch
    import torch.nn as nn
    BACKEND_STATUS['pytorch'] = True
    BACKEND_STATUS['cuda'] = torch.cuda.is_available()
    print(f"[混合推理] PyTorch可用: {torch.__version__}, CUDA: {BACKEND_STATUS['cuda']}")
except ImportError:
    BACKEND_STATUS['pytorch'] = False
    BACKEND_STATUS['cuda'] = False

# 5. OpenVINO
try:
    from openvino.runtime import Core
    BACKEND_STATUS['openvino'] = True
    print(f"[混合推理] OpenVINO可用")
except ImportError:
    BACKEND_STATUS['openvino'] = False


class InferenceBackend(Enum):
    """
    推理后端类型
    """
    TENGINE_BPU = 'tengine_bpu'          # 地平线BPU原生
    ONNX_RUNTIME_CPU = 'onnx_cpu'          # ONNX Runtime CPU
    ONNX_RUNTIME_CUDA = 'onnx_cuda'        # ONNX Runtime CUDA
    TENSORRT = 'tensorrt'                   # TensorRT
    PYTORCH_CUDA = 'pytorch_cuda'          # PyTorch CUDA
    OPENVINO = 'openvino'                   # OpenVINO
    NUMPY_SIMULATION = 'numpy_simulation'   # NumPy模拟（兜底）
    AUTO = 'auto'                           # 自动选择


class StreamType(Enum):
    """
    摄像头流类型
    """
    VISIBLE_LIGHT = 'visible'      # 可见光
    NEAR_INFRARED = 'nir'          # 近红外
    THERMAL = 'thermal'            # 热成像


@dataclass
class InferenceTask:
    """
    推理任务
    """
    task_id: str = ''
    stream_type: StreamType = StreamType.VISIBLE_LIGHT
    camera_id: int = 0
    input_data: np.ndarray = None
    timestamp: float = 0.0
    priority: int = 0  # 0: 正常, 1: 高优先级, -1: 低优先级
    callback: Callable = None


@dataclass
class InferenceResult:
    """
    推理结果
    """
    task_id: str = ''
    stream_type: StreamType = StreamType.VISIBLE_LIGHT
    camera_id: int = 0
    outputs: Dict[str, np.ndarray] = None
    inference_time_ms: float = 0.0
    backend_used: InferenceBackend = InferenceBackend.NUMPY_SIMULATION
    success: bool = True
    error_message: str = ''
    timestamp: float = 0.0


@dataclass
class PoolStatus:
    """
    并发池状态
    """
    pool_size: int = 0
    active_tasks: int = 0
    pending_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    avg_inference_ms: float = 0.0
    current_backend: InferenceBackend = InferenceBackend.AUTO
    throughput_fps: float = 0.0


@dataclass
class HybridBackendConfig:
    """
    混合后端配置
    """
    preferred_backend: InferenceBackend = InferenceBackend.AUTO
    fallback_order: List[InferenceBackend] = field(default_factory=list)
    use_cuda_if_available: bool = True
    use_openvino_if_available: bool = True
    use_tensorrt_if_available: bool = True
    enable_simulation_as_last_resort: bool = True
    model_path: str = ''
    input_shape: Tuple[int, int, int] = (3, 224, 224)


class BaseInferenceBackend:
    """
    推理后端基类
    """
    
    def __init__(self, config: HybridBackendConfig):
        self.config = config
        self._initialized = False
        self._model = None
        self._inference_times: deque = deque(maxlen=1000)
        self._lock = RLock()
    
    def initialize(self) -> bool:
        """
        初始化后端
        """
        raise NotImplementedError
    
    def infer(self, input_data: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        """
        执行推理
        """
        raise NotImplementedError
    
    def get_backend_type(self) -> InferenceBackend:
        """
        获取后端类型
        """
        raise NotImplementedError
    
    def is_available(self) -> bool:
        """
        检查后端是否可用
        """
        raise NotImplementedError
    
    def get_avg_inference_time(self) -> float:
        """
        获取平均推理时间
        """
        with self._lock:
            if len(self._inference_times) == 0:
                return 0.0
            return float(np.mean(self._inference_times))


class TengineBpuBackend(BaseInferenceBackend):
    """
    地平线Tengine BPU后端
    """
    
    def __init__(self, config: HybridBackendConfig):
        super().__init__(config)
        self._graph = None
        self._input_tensor = None
        self._output_tensors = {}
    
    def is_available(self) -> bool:
        return BACKEND_STATUS.get('tengine', False)
    
    def get_backend_type(self) -> InferenceBackend:
        return InferenceBackend.TENGINE_BPU
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        if not self.is_available():
            return False
        
        try:
            tengine.init()
            
            if self.config.model_path.endswith('.onnx'):
                self._graph = tg.create_graph('onnx', self.config.model_path)
            else:
                self._graph = tg.create_graph('tengine', self.config.model_path)
            
            tg.set_graph_device(self._graph, 'BPU')
            tg.prerun_graph(self._graph)
            
            self._input_tensor = tg.get_graph_input_tensor(self._graph, 0, 0)
            
            output_count = tg.get_graph_output_node_number(self._graph)
            for i in range(output_count):
                output_tensor = tg.get_graph_output_tensor(self._graph, i, 0)
                output_name = tg.get_tensor_name(output_tensor)
                self._output_tensors[output_name] = output_tensor
            
            self._initialized = True
            print(f"[Tengine BPU后端] 初始化成功")
            return True
            
        except Exception as e:
            print(f"[Tengine BPU后端] 初始化失败: {e}")
            return False
    
    def infer(self, input_data: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        if not self._initialized:
            if not self.initialize():
                raise RuntimeError("Tengine BPU后端初始化失败")
        
        with self._lock:
            if input_data.ndim == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            start_time = time.time()
            
            tg.set_tensor_shape(self._input_tensor, list(input_data.shape))
            tg.set_tensor_buffer(self._input_tensor, input_data.astype(np.float32))
            tg.run_graph(self._graph, 1)
            
            outputs = {}
            for name, tensor in self._output_tensors.items():
                output_data = tg.get_tensor_buffer(tensor)
                outputs[name] = output_data
            
            inference_time = (time.time() - start_time) * 1000
            self._inference_times.append(inference_time)
            
            return outputs, inference_time


class OnnxRuntimeBackend(BaseInferenceBackend):
    """
    ONNX Runtime后端（支持CPU和CUDA）
    """
    
    def __init__(self, config: HybridBackendConfig, use_cuda: bool = False):
        super().__init__(config)
        self._session = None
        self._use_cuda = use_cuda
        self._input_names = []
        self._output_names = []
    
    def is_available(self) -> bool:
        if not BACKEND_STATUS.get('onnxruntime', False):
            return False
        if self._use_cuda and not BACKEND_STATUS.get('cuda', False):
            return False
        return True
    
    def get_backend_type(self) -> InferenceBackend:
        return InferenceBackend.ONNX_RUNTIME_CUDA if self._use_cuda else InferenceBackend.ONNX_RUNTIME_CPU
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        if not self.is_available():
            return False
        
        try:
            providers = []
            if self._use_cuda:
                providers.append('CUDAExecutionProvider')
            providers.append('CPUExecutionProvider')
            
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 4
            sess_options.inter_op_num_threads = 1
            
            self._session = ort.InferenceSession(
                self.config.model_path,
                sess_options=sess_options,
                providers=providers
            )
            
            self._input_names = [i.name for i in self._session.get_inputs()]
            self._output_names = [o.name for o in self._session.get_outputs()]
            
            self._initialized = True
            device = 'CUDA' if self._use_cuda else 'CPU'
            print(f"[ONNX Runtime后端 ({device})] 初始化成功")
            return True
            
        except Exception as e:
            print(f"[ONNX Runtime后端] 初始化失败: {e}")
            return False
    
    def infer(self, input_data: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        if not self._initialized:
            if not self.initialize():
                raise RuntimeError("ONNX Runtime后端初始化失败")
        
        with self._lock:
            if input_data.ndim == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            start_time = time.time()
            
            input_dict = {self._input_names[0]: input_data.astype(np.float32)}
            outputs_list = self._session.run(self._output_names, input_dict)
            
            outputs = {}
            for name, output in zip(self._output_names, outputs_list):
                outputs[name] = output
            
            inference_time = (time.time() - start_time) * 1000
            self._inference_times.append(inference_time)
            
            return outputs, inference_time


class PyTorchCudaBackend(BaseInferenceBackend):
    """
    PyTorch CUDA后端
    """
    
    def __init__(self, config: HybridBackendConfig):
        super().__init__(config)
        self._model = None
        self._device = 'cuda'
    
    def is_available(self) -> bool:
        return BACKEND_STATUS.get('pytorch', False) and BACKEND_STATUS.get('cuda', False)
    
    def get_backend_type(self) -> InferenceBackend:
        return InferenceBackend.PYTORCH_CUDA
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        if not self.is_available():
            return False
        
        try:
            from src.native_chip_horizon import HorizonNativeModel
            
            # 创建模型
            native_model = HorizonNativeModel(
                input_shape=self.config.input_shape,
                num_classes=3
            )
            self._model = native_model.get_pytorch_model()
            
            # 尝试加载权重（如果有）
            model_dir = os.path.dirname(self.config.model_path)
            checkpoint_path = os.path.join(model_dir, 'checkpoint.pth')
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=self._device)
                if 'model_state_dict' in checkpoint:
                    self._model.load_state_dict(checkpoint['model_state_dict'])
            
            self._model.to(self._device)
            self._model.eval()
            
            self._initialized = True
            print(f"[PyTorch CUDA后端] 初始化成功，设备: {torch.cuda.get_device_name(0)}")
            return True
            
        except Exception as e:
            print(f"[PyTorch CUDA后端] 初始化失败: {e}")
            return False
    
    def infer(self, input_data: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        if not self._initialized:
            if not self.initialize():
                raise RuntimeError("PyTorch CUDA后端初始化失败")
        
        with self._lock:
            with torch.no_grad():
                if input_data.ndim == 3:
                    input_data = np.expand_dims(input_data, axis=0)
                
                start_time = time.time()
                
                input_tensor = torch.from_numpy(input_data).float().to(self._device)
                output_dict = self._model(input_tensor)
                
                outputs = {}
                for key, value in output_dict.items():
                    outputs[key] = value.cpu().numpy()
                
                inference_time = (time.time() - start_time) * 1000
                self._inference_times.append(inference_time)
                
                return outputs, inference_time


class OpenVinoBackend(BaseInferenceBackend):
    """
    OpenVINO后端
    """
    
    def __init__(self, config: HybridBackendConfig):
        super().__init__(config)
        self._core = None
        self._compiled_model = None
        self._infer_request = None
        self._input_name = None
        self._output_names = []
    
    def is_available(self) -> bool:
        return BACKEND_STATUS.get('openvino', False)
    
    def get_backend_type(self) -> InferenceBackend:
        return InferenceBackend.OPENVINO
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        if not self.is_available():
            return False
        
        try:
            self._core = Core()
            
            # 读取模型
            model = self._core.read_model(model=self.config.model_path)
            
            # 编译模型（自动选择最佳设备）
            self._compiled_model = self._core.compile_model(model=model, device_name='AUTO')
            
            # 创建推理请求
            self._infer_request = self._compiled_model.create_infer_request()
            
            # 获取输入输出名称
            self._input_name = self._compiled_model.inputs[0].get_any_name()
            self._output_names = [output.get_any_name() for output in self._compiled_model.outputs]
            
            self._initialized = True
            print(f"[OpenVINO后端] 初始化成功")
            return True
            
        except Exception as e:
            print(f"[OpenVINO后端] 初始化失败: {e}")
            return False
    
    def infer(self, input_data: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        if not self._initialized:
            if not self.initialize():
                raise RuntimeError("OpenVINO后端初始化失败")
        
        with self._lock:
            if input_data.ndim == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            start_time = time.time()
            
            # 执行推理
            self._infer_request.infer(inputs={self._input_name: input_data.astype(np.float32)})
            
            # 获取输出
            outputs = {}
            for name in self._output_names:
                outputs[name] = self._infer_request.get_output_tensor(name).data
            
            inference_time = (time.time() - start_time) * 1000
            self._inference_times.append(inference_time)
            
            return outputs, inference_time


class NumpySimulationBackend(BaseInferenceBackend):
    """
    NumPy模拟后端（兜底方案）
    """
    
    def __init__(self, config: HybridBackendConfig):
        super().__init__(config)
        self._simulation_delay_ms = 15.0  # 模拟15ms推理时间
    
    def is_available(self) -> bool:
        return True  # 始终可用
    
    def get_backend_type(self) -> InferenceBackend:
        return InferenceBackend.NUMPY_SIMULATION
    
    def initialize(self) -> bool:
        self._initialized = True
        print(f"[NumPy模拟后端] 初始化成功（兜底方案）")
        return True
    
    def infer(self, input_data: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        with self._lock:
            if input_data.ndim == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            batch_size = input_data.shape[0]
            
            start_time = time.time()
            
            # 模拟延迟
            time.sleep(self._simulation_delay_ms / 1000.0)
            
            # 生成模拟输出
            class_logits = np.random.randn(batch_size, 3).astype(np.float32)
            eye_openness = np.random.rand(batch_size, 1).astype(np.float32)
            blink_confidence = np.random.rand(batch_size, 1).astype(np.float32)
            
            outputs = {
                'class_logits': class_logits,
                'eye_openness': eye_openness,
                'blink_confidence': blink_confidence
            }
            
            inference_time = (time.time() - start_time) * 1000
            self._inference_times.append(inference_time)
            
            return outputs, inference_time


class HybridInferenceEngine:
    """
    混合推理引擎
    自动选择最佳可用后端，支持自动降级
    """
    
    def __init__(self, config: HybridBackendConfig):
        self.config = config
        self._active_backend: Optional[BaseInferenceBackend] = None
        self._all_backends: List[BaseInferenceBackend] = []
        self._fallback_chain: List[BaseInferenceBackend] = []
        self._initialized = False
        self._lock = RLock()
        
        # 性能统计
        self._total_inferences = 0
        self._backend_usage_counts: Dict[InferenceBackend, int] = {}
        self._inference_times: deque = deque(maxlen=1000)
    
    def _create_backend_chain(self) -> List[BaseInferenceBackend]:
        """
        创建后端降级链
        优先级从高到低
        """
        backends = []
        
        # 1. 优先使用指定的后端
        if self.config.preferred_backend == InferenceBackend.TENGINE_BPU:
            backends.append(TengineBpuBackend(self.config))
        
        elif self.config.preferred_backend == InferenceBackend.PYTORCH_CUDA:
            if self.config.use_cuda_if_available:
                backends.append(PyTorchCudaBackend(self.config))
        
        elif self.config.preferred_backend == InferenceBackend.TENSORRT:
            if self.config.use_tensorrt_if_available:
                try:
                    from src.model_quantization import TensorRTInferenceEngine
                    # TODO: 封装TensorRT后端
                    pass
                except:
                    pass
        
        elif self.config.preferred_backend == InferenceBackend.OPENVINO:
            if self.config.use_openvino_if_available:
                backends.append(OpenVinoBackend(self.config))
        
        elif self.config.preferred_backend == InferenceBackend.ONNX_RUNTIME_CUDA:
            if self.config.use_cuda_if_available:
                backends.append(OnnxRuntimeBackend(self.config, use_cuda=True))
        
        elif self.config.preferred_backend == InferenceBackend.ONNX_RUNTIME_CPU:
            backends.append(OnnxRuntimeBackend(self.config, use_cuda=False))
        
        # 2. 自动选择模式：添加所有可用后端
        if self.config.preferred_backend == InferenceBackend.AUTO or not backends:
            # 优先级：Tengine BPU > PyTorch CUDA > ONNX CUDA > OpenVINO > ONNX CPU > NumPy
            
            # Tengine BPU（最高优先级，如果有真实硬件）
            backends.append(TengineBpuBackend(self.config))
            
            # PyTorch CUDA
            if self.config.use_cuda_if_available:
                backends.append(PyTorchCudaBackend(self.config))
            
            # ONNX CUDA
            if self.config.use_cuda_if_available:
                backends.append(OnnxRuntimeBackend(self.config, use_cuda=True))
            
            # OpenVINO
            if self.config.use_openvino_if_available:
                backends.append(OpenVinoBackend(self.config))
            
            # ONNX CPU
            backends.append(OnnxRuntimeBackend(self.config, use_cuda=False))
        
        # 3. 最后添加NumPy模拟（兜底）
        if self.config.enable_simulation_as_last_resort:
            backends.append(NumpySimulationBackend(self.config))
        
        return backends
    
    def initialize(self) -> bool:
        """
        初始化混合引擎
        尝试按优先级初始化后端，选择第一个可用的
        """
        with self._lock:
            if self._initialized:
                return True
            
            print(f"\n[混合推理引擎] 开始初始化...")
            print(f"[混合推理引擎] 模型路径: {self.config.model_path}")
            
            # 创建后端链
            self._fallback_chain = self._create_backend_chain()
            
            # 尝试初始化每个后端
            available_backends = []
            for i, backend in enumerate(self._fallback_chain):
                backend_type = backend.get_backend_type()
                print(f"[混合推理引擎] 尝试后端 {i+1}/{len(self._fallback_chain)}: {backend_type.value}")
                
                if backend.initialize():
                    available_backends.append(backend)
                    self._backend_usage_counts[backend_type] = 0
                    print(f"[混合推理引擎] ✓ 后端可用: {backend_type.value}")
                else:
                    print(f"[混合推理引擎] ✗ 后端不可用: {backend_type.value}")
            
            if not available_backends:
                raise RuntimeError("没有可用的推理后端！")
            
            # 选择第一个可用的后端作为活动后端
            self._active_backend = available_backends[0]
            self._all_backends = available_backends
            
            print(f"\n[混合推理引擎] 初始化完成！")
            print(f"[混合推理引擎] 活动后端: {self._active_backend.get_backend_type().value}")
            print(f"[混合推理引擎] 可用后端数量: {len(available_backends)}")
            
            self._initialized = True
            return True
    
    def _try_fallback(self, current_error: str) -> bool:
        """
        尝试降级到下一个可用后端
        
        返回:
            是否成功降级
        """
        with self._lock:
            if not self._fallback_chain:
                return False
            
            # 找到当前后端的位置
            current_idx = -1
            for i, backend in enumerate(self._fallback_chain):
                if backend == self._active_backend:
                    current_idx = i
                    break
            
            # 尝试下一个后端
            for i in range(current_idx + 1, len(self._fallback_chain)):
                next_backend = self._fallback_chain[i]
                if next_backend.is_available() or next_backend.initialize():
                    print(f"[混合推理引擎] 降级到后端: {next_backend.get_backend_type().value}")
                    print(f"[混合推理引擎] 原因: {current_error}")
                    self._active_backend = next_backend
                    return True
            
            return False
    
    def infer(self, input_data: np.ndarray, max_retries: int = 2) -> Tuple[Dict[str, np.ndarray], float, InferenceBackend]:
        """
        执行推理（带自动降级）
        
        参数:
            input_data: 输入数据
            max_retries: 最大重试/降级次数
            
        返回:
            (输出字典, 推理时间ms, 使用的后端)
        """
        if not self._initialized:
            self.initialize()
        
        retries = 0
        last_error = ""
        
        while retries <= max_retries:
            try:
                with self._lock:
                    backend = self._active_backend
                    backend_type = backend.get_backend_type()
                
                outputs, inference_time = backend.infer(input_data)
                
                # 更新统计
                with self._lock:
                    self._total_inferences += 1
                    self._backend_usage_counts[backend_type] = \
                        self._backend_usage_counts.get(backend_type, 0) + 1
                    self._inference_times.append(inference_time)
                
                return outputs, inference_time, backend_type
                
            except Exception as e:
                last_error = str(e)
                retries += 1
                
                if retries <= max_retries:
                    print(f"[混合推理引擎] 推理失败，尝试降级 (重试 {retries}/{max_retries}): {last_error}")
                    if not self._try_fallback(last_error):
                        break
                else:
                    break
        
        # 如果所有后端都失败
        raise RuntimeError(f"所有推理后端都失败了。最后错误: {last_error}")
    
    def get_active_backend(self) -> InferenceBackend:
        """
        获取当前活动后端
        """
        with self._lock:
            if self._active_backend:
                return self._active_backend.get_backend_type()
            return InferenceBackend.NUMPY_SIMULATION
    
    def get_avg_inference_time(self) -> float:
        """
        获取平均推理时间
        """
        with self._lock:
            if len(self._inference_times) == 0:
                return 0.0
            return float(np.mean(self._inference_times))
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        """
        with self._lock:
            return {
                'total_inferences': self._total_inferences,
                'active_backend': self._active_backend.get_backend_type().value if self._active_backend else None,
                'backend_usage': {k.value: v for k, v in self._backend_usage_counts.items()},
                'avg_inference_ms': self.get_avg_inference_time(),
                'available_backends': [b.get_backend_type().value for b in self._all_backends]
            }


class DualStreamCameraSimulator:
    """
    双流摄像头模拟器
    模拟长春5月光照变化剧烈的场景
    同时生成可见光和近红外两路数据
    """
    
    def __init__(self,
                 input_shape: Tuple[int, int, int] = (3, 224, 224),
                 num_cameras: int = 2):
        """
        初始化双流摄像头模拟器
        
        参数:
            input_shape: 输入形状 (C, H, W)
            num_cameras: 摄像头数量（默认2个：可见光 + NIR）
        """
        self.input_shape = input_shape
        self.num_cameras = num_cameras
        self._frame_counter = 0
        self._start_time = time.time()
        
        # 长春5月光照配置
        self._illumination_config = {
            'daytime_start_hour': 5,
            'daytime_end_hour': 19,
            'typical_day_lux': 5000,
            'typical_night_lux': 50,
            'max_lux': 80000,
            'min_lux': 10
        }
        
        print(f"[双流摄像头模拟器] 初始化完成")
        print(f"[双流摄像头模拟器] 输入形状: {input_shape}")
        print(f"[双流摄像头模拟器] 摄像头数量: {num_cameras} (可见光 + NIR)")
    
    def _get_current_illumination_factor(self) -> float:
        """
        获取当前光照因子（模拟长春5月光照变化）
        返回 0.0-1.0 的光照因子
        """
        current_hour = datetime.now().hour
        config = self._illumination_config
        
        # 简化的光照模型
        if config['daytime_start_hour'] <= current_hour < config['daytime_end_hour']:
            # 白天：使用正弦曲线模拟
            hour_from_sunrise = current_hour - config['daytime_start_hour']
            day_duration = config['daytime_end_hour'] - config['daytime_start_hour']
            factor = 0.3 + 0.7 * np.sin(hour_from_sunrise / day_duration * np.pi)
        else:
            # 夜晚
            factor = 0.1
        
        # 添加随机波动（模拟云层遮挡等）
        noise = np.random.uniform(-0.1, 0.1)
        factor = np.clip(factor + noise, 0.05, 1.0)
        
        return factor
    
    def _generate_frame(self,
                        stream_type: StreamType,
                        illumination_factor: float) -> np.ndarray:
        """
        生成一帧图像数据
        
        参数:
            stream_type: 流类型
            illumination_factor: 光照因子 0.0-1.0
            
        返回:
            图像数据 (C, H, W)
        """
        c, h, w = self.input_shape
        
        # 基础图像（随机噪声模拟真实图像）
        base_image = np.random.randn(c, h, w).astype(np.float32) * 0.1
        
        # 根据光照调整
        if stream_type == StreamType.VISIBLE_LIGHT:
            # 可见光：受光照影响大
            brightness = illumination_factor
            contrast = 0.5 + 0.5 * illumination_factor
            
            # 强光下可能过曝
            if illumination_factor > 0.9:
                overexposure = (illumination_factor - 0.9) * 5
                base_image = np.clip(base_image + overexposure, 0, 1)
            
            # 暗光下噪声增加
            if illumination_factor < 0.2:
                noise = np.random.randn(c, h, w).astype(np.float32) * 0.2
                base_image += noise
        
        elif stream_type == StreamType.NEAR_INFRARED:
            # NIR：受光照影响小
            brightness = 0.5 + 0.3 * illumination_factor
            contrast = 0.7  # NIR对比度相对稳定
            
            # NIR穿透特性：强光下效果更好
            if illumination_factor > 0.5:
                base_image *= 1.2
        
        # 标准化
        base_image = (base_image - np.mean(base_image)) / (np.std(base_image) + 1e-8)
        
        return base_image
    
    def capture(self) -> Dict[StreamType, InferenceTask]:
        """
        捕获一帧图像（所有流同时）
        
        返回:
            流类型到推理任务的映射
        """
        self._frame_counter += 1
        current_time = time.time()
        
        # 获取当前光照因子
        illumination_factor = self._get_current_illumination_factor()
        
        tasks = {}
        
        # 可见光流
        visible_frame = self._generate_frame(StreamType.VISIBLE_LIGHT, illumination_factor)
        tasks[StreamType.VISIBLE_LIGHT] = InferenceTask(
            task_id=f'visible_{self._frame_counter}_{int(current_time*1000)}',
            stream_type=StreamType.VISIBLE_LIGHT,
            camera_id=0,
            input_data=visible_frame,
            timestamp=current_time,
            priority=0
        )
        
        # NIR流
        nir_frame = self._generate_frame(StreamType.NEAR_INFRARED, illumination_factor)
        tasks[StreamType.NEAR_INFRARED] = InferenceTask(
            task_id=f'nir_{self._frame_counter}_{int(current_time*1000)}',
            stream_type=StreamType.NEAR_INFRARED,
            camera_id=1,
            input_data=nir_frame,
            timestamp=current_time,
            priority=0
        )
        
        return tasks
    
    def get_illumination_status(self) -> Dict[str, Any]:
        """
        获取当前光照状态
        
        返回:
            光照状态字典
        """
        factor = self._get_current_illumination_factor()
        config = self._illumination_config
        
        return {
            'illumination_factor': factor,
            'lux_estimate': config['min_lux'] + factor * (config['max_lux'] - config['min_lux']),
            'is_daytime': config['daytime_start_hour'] <= datetime.now().hour < config['daytime_end_hour'],
            'frame_count': self._frame_counter,
            'elapsed_seconds': time.time() - self._start_time
        }


from datetime import datetime


class MultiInstanceInferencePool:
    """
    多实例推理并发池
    工业级实现，支持：
    - 线程池管理多个推理实例
    - 任务队列和优先级
    - 双流摄像头输入
    - 资源竞争解决
    - 性能监控
    """
    
    def __init__(self,
                 hybrid_config: HybridBackendConfig,
                 pool_size: int = 4,
                 max_queue_size: int = 1000):
        """
        初始化多实例推理池
        
        参数:
            hybrid_config: 混合推理配置
            pool_size: 线程池大小（推理实例数量）
            max_queue_size: 最大任务队列大小
        """
        self.hybrid_config = hybrid_config
        self.pool_size = pool_size
        self.max_queue_size = max_queue_size
        
        # 任务队列（使用线程安全队列）
        self._task_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._result_callbacks: Dict[str, Callable] = {}
        
        # 推理引擎池
        self._engines: List[HybridInferenceEngine] = []
        self._engine_locks: List[Lock] = []
        
        # 线程池
        self._executor: Optional[ThreadPoolExecutor] = None
        self._worker_threads: List[threading.Thread] = []
        
        # 状态标志
        self._running = False
        self._initialized = False
        self._shutdown = False
        
        # 性能统计
        self._stats_lock = Lock()
        self._total_tasks_submitted = 0
        self._total_tasks_completed = 0
        self._total_tasks_failed = 0
        self._inference_times: deque = deque(maxlen=10000)
        self._task_latencies: deque = deque(maxlen=10000)
        
        # 双流摄像头模拟器
        self._camera_simulator = DualStreamCameraSimulator(
            input_shape=hybrid_config.input_shape
        )
        
        print(f"[多实例推理池] 初始化配置")
        print(f"[多实例推理池] 池大小: {pool_size}")
        print(f"[多实例推理池] 最大队列: {max_queue_size}")
    
    def initialize(self) -> bool:
        """
        初始化推理池
        创建多个HybridInferenceEngine实例
        """
        if self._initialized:
            return True
        
        print(f"\n[多实例推理池] 开始初始化...")
        
        # 创建多个推理引擎实例
        for i in range(self.pool_size):
            print(f"[多实例推理池] 创建推理引擎实例 {i+1}/{self.pool_size}")
            
            engine = HybridInferenceEngine(self.hybrid_config)
            if not engine.initialize():
                print(f"[多实例推理池] 警告：引擎 {i+1} 初始化失败")
                continue
            
            self._engines.append(engine)
            self._engine_locks.append(Lock())
        
        if not self._engines:
            raise RuntimeError("没有成功初始化任何推理引擎！")
        
        print(f"\n[多实例推理池] 成功初始化 {len(self._engines)}/{self.pool_size} 个推理引擎")
        
        # 创建线程池
        self._executor = ThreadPoolExecutor(
            max_workers=len(self._engines),
            thread_name_prefix='inference_worker'
        )
        
        self._initialized = True
        self._running = True
        
        # 启动工作线程
        self._start_workers()
        
        print(f"[多实例推理池] 初始化完成！")
        return True
    
    def _start_workers(self):
        """
        启动工作线程
        """
        for i in range(len(self._engines)):
            worker = threading.Thread(
                target=self._worker_loop,
                args=(i,),
                daemon=True,
                name=f'inference_worker_{i}'
            )
            worker.start()
            self._worker_threads.append(worker)
        
        print(f"[多实例推理池] 已启动 {len(self._worker_threads)} 个工作线程")
    
    def _worker_loop(self, engine_index: int):
        """
        工作线程主循环
        
        参数:
            engine_index: 引擎索引
        """
        engine = self._engines[engine_index]
        lock = self._engine_locks[engine_index]
        
        print(f"[多实例推理池] 工作线程 {engine_index} 启动，使用引擎: {engine.get_active_backend().value}")
        
        while self._running and not self._shutdown:
            try:
                # 从队列获取任务（带超时）
                try:
                    task: InferenceTask = self._task_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                # 记录任务开始时间
                task_start_time = time.time()
                queue_wait_time = task_start_time - task.timestamp
                
                # 执行推理
                try:
                    with lock:
                        outputs, inference_time, backend_used = engine.infer(task.input_data)
                    
                    # 构建结果
                    result = InferenceResult(
                        task_id=task.task_id,
                        stream_type=task.stream_type,
                        camera_id=task.camera_id,
                        outputs=outputs,
                        inference_time_ms=inference_time,
                        backend_used=backend_used,
                        success=True,
                        timestamp=time.time()
                    )
                    
                    # 更新统计
                    with self._stats_lock:
                        self._total_tasks_completed += 1
                        self._inference_times.append(inference_time)
                        self._task_latencies.append(time.time() - task.timestamp)
                    
                    # 调用回调
                    if task.callback:
                        try:
                            task.callback(result)
                        except Exception as e:
                            print(f"[多实例推理池] 回调执行失败: {e}")
                    
                except Exception as e:
                    # 推理失败
                    with self._stats_lock:
                        self._total_tasks_failed += 1
                    
                    result = InferenceResult(
                        task_id=task.task_id,
                        stream_type=task.stream_type,
                        camera_id=task.camera_id,
                        outputs=None,
                        inference_time_ms=0,
                        backend_used=engine.get_active_backend(),
                        success=False,
                        error_message=str(e),
                        timestamp=time.time()
                    )
                    
                    if task.callback:
                        try:
                            task.callback(result)
                        except:
                            pass
                
                # 标记任务完成
                self._task_queue.task_done()
                
            except Exception as e:
                if not self._shutdown:
                    print(f"[多实例推理池] 工作线程异常: {e}")
        
        print(f"[多实例推理池] 工作线程 {engine_index} 退出")
    
    def submit_task(self, task: InferenceTask) -> bool:
        """
        提交推理任务
        
        参数:
            task: 推理任务
            
        返回:
            是否成功提交
        """
        if not self._initialized or not self._running:
            raise RuntimeError("推理池未初始化或已停止")
        
        try:
            self._task_queue.put(task, block=False)
            with self._stats_lock:
                self._total_tasks_submitted += 1
            return True
        except queue.Full:
            print(f"[多实例推理池] 任务队列已满，丢弃任务: {task.task_id}")
            return False
    
    def submit_dual_stream(self, callback: Callable = None) -> Tuple[bool, bool]:
        """
        提交双流任务（可见光 + NIR）
        
        参数:
            callback: 结果回调
            
        返回:
            (可见光任务是否提交成功, NIR任务是否提交成功)
        """
        # 从摄像头模拟器获取帧
        tasks = self._camera_simulator.capture()
        
        visible_success = False
        nir_success = False
        
        if StreamType.VISIBLE_LIGHT in tasks:
            visible_task = tasks[StreamType.VISIBLE_LIGHT]
            visible_task.callback = callback
            visible_success = self.submit_task(visible_task)
        
        if StreamType.NEAR_INFRARED in tasks:
            nir_task = tasks[StreamType.NEAR_INFRARED]
            nir_task.callback = callback
            nir_success = self.submit_task(nir_task)
        
        return visible_success, nir_success
    
    def get_status(self) -> PoolStatus:
        """
        获取池状态
        
        返回:
            池状态对象
        """
        with self._stats_lock:
            avg_inference = 0.0
            if len(self._inference_times) > 0:
                avg_inference = float(np.mean(self._inference_times))
            
            # 计算吞吐量
            elapsed = time.time() - self._camera_simulator._start_time
            throughput = 0.0
            if elapsed > 0 and self._total_tasks_completed > 0:
                throughput = self._total_tasks_completed / elapsed
            
            # 获取当前后端
            current_backend = InferenceBackend.NUMPY_SIMULATION
            if self._engines:
                current_backend = self._engines[0].get_active_backend()
            
            return PoolStatus(
                pool_size=len(self._engines),
                active_tasks=self._total_tasks_submitted - self._total_tasks_completed - self._total_tasks_failed,
                pending_tasks=self._task_queue.qsize(),
                completed_tasks=self._total_tasks_completed,
                failed_tasks=self._total_tasks_failed,
                avg_inference_ms=avg_inference,
                current_backend=current_backend,
                throughput_fps=throughput
            )
    
    def get_illumination_status(self) -> Dict[str, Any]:
        """
        获取光照状态
        """
        return self._camera_simulator.get_illumination_status()
    
    def shutdown(self, wait: bool = True):
        """
        关闭推理池
        
        参数:
            wait: 是否等待所有任务完成
        """
        print(f"\n[多实例推理池] 开始关闭...")
        
        self._shutdown = True
        self._running = False
        
        if wait:
            print(f"[多实例推理池] 等待队列清空...")
            self._task_queue.join()
        
        # 关闭线程池
        if self._executor:
            self._executor.shutdown(wait=wait)
        
        print(f"[多实例推理池] 已关闭")
        print(f"[多实例推理池] 统计:")
        status = self.get_status()
        print(f"  - 已完成任务: {status.completed_tasks}")
        print(f"  - 失败任务: {status.failed_tasks}")
        print(f"  - 平均推理时间: {status.avg_inference_ms:.2f} ms")
        print(f"  - 吞吐量: {status.throughput_fps:.2f} FPS")


# ==========================================================================
# 使用示例
# ==========================================================================

def example_hybrid_inference():
    """
    混合推理引擎使用示例
    """
    print("=" * 60)
    print("混合推理引擎示例")
    print("=" * 60)
    
    # 创建配置
    config = HybridBackendConfig(
        preferred_backend=InferenceBackend.AUTO,
        use_cuda_if_available=True,
        use_openvino_if_available=True,
        model_path='models/native/horizon/fatigue_model.onnx',
        input_shape=(3, 224, 224)
    )
    
    # 创建混合引擎
    engine = HybridInferenceEngine(config)
    engine.initialize()
    
    # 打印统计
    stats = engine.get_stats()
    print(f"\n引擎状态:")
    print(f"  活动后端: {stats['active_backend']}")
    print(f"  可用后端: {stats['available_backends']}")
    
    # 执行推理
    print(f"\n执行推理测试...")
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    for i in range(5):
        outputs, inference_time, backend = engine.infer(dummy_input)
        print(f"  推理 {i+1}: {inference_time:.2f} ms, 后端: {backend.value}")
    
    # 打印最终统计
    stats = engine.get_stats()
    print(f"\n最终统计:")
    print(f"  总推理次数: {stats['total_inferences']}")
    print(f"  平均推理时间: {engine.get_avg_inference_time():.2f} ms")
    print(f"  后端使用统计: {stats['backend_usage']}")


def example_multi_instance_pool():
    """
    多实例推理池使用示例
    """
    print("\n" + "=" * 60)
    print("多实例推理池示例（工业级）")
    print("=" * 60)
    
    # 创建配置
    config = HybridBackendConfig(
        preferred_backend=InferenceBackend.AUTO,
        use_cuda_if_available=True,
        use_openvino_if_available=True,
        model_path='models/native/horizon/fatigue_model.onnx',
        input_shape=(3, 224, 224)
    )
    
    # 创建推理池
    pool = MultiInstanceInferencePool(
        hybrid_config=config,
        pool_size=2,  # 2个推理实例
        max_queue_size=100
    )
    
    # 结果存储
    results = []
    
    def result_callback(result: InferenceResult):
        """
        结果回调函数
        """
        results.append(result)
        status = "✓" if result.success else "✗"
        print(f"[{status}] {result.stream_type.value} 任务 {result.task_id[-8:]}: "
              f"{result.inference_time_ms:.2f}ms, 后端: {result.backend_used.value}")
    
    try:
        # 初始化
        pool.initialize()
        
        # 打印光照状态
        illum_status = pool.get_illumination_status()
        print(f"\n当前光照状态:")
        print(f"  光照因子: {illum_status['illumination_factor']:.2f}")
        print(f"  估计照度: {illum_status['lux_estimate']:.0f} lux")
        print(f"  是否白天: {illum_status['is_daytime']}")
        
        # 提交双流任务（模拟长春5月光照变化场景）
        print(f"\n开始双流推理测试（可见光 + NIR）...")
        print(f"模拟场景: 长春5月，光照变化剧烈\n")
        
        num_iterations = 10
        for i in range(num_iterations):
            print(f"\n--- 第 {i+1}/{num_iterations} 帧 ---")
            
            # 提交双流任务
            visible_ok, nir_ok = pool.submit_dual_stream(callback=result_callback)
            
            # 模拟摄像头帧率（30FPS）
            time.sleep(1/30)
            
            # 定期打印状态
            if (i + 1) % 5 == 0:
                status = pool.get_status()
                print(f"\n  池状态:")
                print(f"    活跃任务: {status.active_tasks}")
                print(f"    队列等待: {status.pending_tasks}")
                print(f"    已完成: {status.completed_tasks}")
                print(f"    平均推理: {status.avg_inference_ms:.2f} ms")
                print(f"    吞吐量: {status.throughput_fps:.2f} FPS")
        
        # 等待所有任务完成
        print(f"\n等待所有任务完成...")
        time.sleep(1)
        
    finally:
        # 关闭池
        pool.shutdown(wait=True)
    
    # 打印最终结果统计
    print(f"\n" + "=" * 60)
    print("测试完成统计")
    print("=" * 60)
    
    status = pool.get_status()
    print(f"总任务数: {status.completed_tasks + status.failed_tasks}")
    print(f"成功: {status.completed_tasks}")
    print(f"失败: {status.failed_tasks}")
    print(f"平均推理时间: {status.avg_inference_ms:.2f} ms")
    print(f"总吞吐量: {status.throughput_fps:.2f} FPS")
    
    # 统计各流的性能
    if results:
        visible_times = [r.inference_time_ms for r in results if r.stream_type == StreamType.VISIBLE_LIGHT]
        nir_times = [r.inference_time_ms for r in results if r.stream_type == StreamType.NEAR_INFRARED]
        
        print(f"\n流性能统计:")
        if visible_times:
            print(f"  可见光流: 平均 {np.mean(visible_times):.2f} ms, 共 {len(visible_times)} 帧")
        if nir_times:
            print(f"  NIR流:     平均 {np.mean(nir_times):.2f} ms, 共 {len(nir_times)} 帧")
    
    print("=" * 60)


if __name__ == "__main__":
    example_hybrid_inference()
    example_multi_instance_pool()
