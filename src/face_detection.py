import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional


class FaceDetector:
    def __init__(self, 
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        初始化人脸检测器
        
        参数:
            min_detection_confidence: 检测置信度阈值
            min_tracking_confidence: 跟踪置信度阈值
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.drawing_spec = self.mp_drawing.DrawingSpec(
            thickness=1, circle_radius=1
        )
        
        # 关键点索引定义
        # 左眼关键点 (33, 160, 158, 133, 153, 144)
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        # 右眼关键点 (362, 385, 387, 263, 373, 380)
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        # 嘴巴关键点 (13, 14, 312, 78, 95, 88)
        self.MOUTH = [13, 14, 312, 78, 95, 88]
        # 脸部轮廓关键点
        self.FACE_OUTLINE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 
                              361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 
                              176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162,
                              21, 54, 103, 67, 109]
        
    def detect(self, image: np.ndarray) -> Optional[List[Tuple[float, float, float]]]:
        """
        检测图像中的人脸关键点
        
        参数:
            image: 输入图像 (BGR格式)
            
        返回:
            人脸关键点列表 [(x, y, z), ...] 或 None
        """
        # 将图像从BGR转换为RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        
        # 处理图像
        results = self.face_mesh.process(image_rgb)
        
        image_rgb.flags.writeable = True
        
        if results.multi_face_landmarks:
            # 获取第一个检测到的人脸
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = []
            
            for landmark in face_landmarks.landmark:
                landmarks.append((landmark.x, landmark.y, landmark.z))
                
            return landmarks
        else:
            return None
    
    def draw_landmarks(self, 
                        image: np.ndarray, 
                        landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
        """
        在图像上绘制人脸关键点
        
        参数:
            image: 输入图像
            landmarks: 人脸关键点列表
            
        返回:
            绘制了关键点的图像
        """
        h, w, _ = image.shape
        image_copy = image.copy()
        
        # 绘制眼睛关键点
        for eye in [self.LEFT_EYE, self.RIGHT_EYE]:
            for idx in eye:
                x = int(landmarks[idx][0] * w)
                y = int(landmarks[idx][1] * h)
                cv2.circle(image_copy, (x, y), 2, (0, 255, 0), -1)
        
        # 绘制嘴巴关键点
        for idx in self.MOUTH:
            x = int(landmarks[idx][0] * w)
            y = int(landmarks[idx][1] * h)
            cv2.circle(image_copy, (x, y), 2, (0, 0, 255), -1)
        
        # 绘制脸部轮廓
        for idx in self.FACE_OUTLINE:
            x = int(landmarks[idx][0] * w)
            y = int(landmarks[idx][1] * h)
            cv2.circle(image_copy, (x, y), 1, (255, 255, 0), -1)
            
        return image_copy
    
    def get_eye_landmarks(self, 
                           landmarks: List[Tuple[float, float, float]], 
                           eye: str) -> List[Tuple[float, float, float]]:
        """
        获取眼睛的关键点
        
        参数:
            landmarks: 所有人脸关键点
            eye: 'left' 或 'right'
            
        返回:
            眼睛关键点列表
        """
        if eye.lower() == 'left':
            return [landmarks[i] for i in self.LEFT_EYE]
        elif eye.lower() == 'right':
            return [landmarks[i] for i in self.RIGHT_EYE]
        else:
            raise ValueError("eye参数必须为 'left' 或 'right'")
    
    def get_mouth_landmarks(self, 
                             landmarks: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        获取嘴巴的关键点
        
        参数:
            landmarks: 所有人脸关键点
            
        返回:
            嘴巴关键点列表
        """
        return [landmarks[i] for i in self.MOUTH]
    
    def calculate_face_bounding_box(self, 
                                     landmarks: List[Tuple[float, float, float]],
                                     image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """
        计算人脸的边界框
        
        参数:
            landmarks: 人脸关键点
            image_shape: 图像形状 (height, width)
            
        返回:
            边界框坐标 (x_min, y_min, x_max, y_max)
        """
        h, w = image_shape
        x_coords = [landmark[0] * w for landmark in landmarks]
        y_coords = [landmark[1] * h for landmark in landmarks]
        
        x_min = int(min(x_coords))
        y_min = int(min(y_coords))
        x_max = int(max(x_coords))
        y_max = int(max(y_coords))
        
        return (x_min, y_min, x_max, y_max)
    
    def release(self):
        """
        释放资源
        """
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()
