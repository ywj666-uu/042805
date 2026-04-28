import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import deque


class HeadPoseEstimator:
    def __init__(self,
                 yaw_threshold: float = 25.0,
                 pitch_threshold: float = 20.0,
                 consec_frames_threshold: int = 60,
                 image_width: int = 640,
                 image_height: int = 480):
        """
        初始化头部姿态估计器
        
        参数:
            yaw_threshold: 左右偏角阈值（度）
            pitch_threshold: 上下倾角阈值（度）
            consec_frames_threshold: 异常姿态连续帧数阈值
            image_width: 图像宽度
            image_height: 图像高度
        """
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.consec_frames_threshold = consec_frames_threshold
        self.image_width = image_width
        self.image_height = image_height
        
        # 状态跟踪
        self.abnormal_pose_frames = 0
        self.is_abnormal_pose = False
        
        # 历史姿态数据（用于平滑）
        self.pose_history = deque(maxlen=10)  # 存储最近10帧的姿态
        
        # 3D人脸模型点（基于通用人脸模型）
        self.face_model_3d = np.array([
            (0.0, 0.0, 0.0),             # 鼻尖
            (0.0, -330.0, -65.0),        # 下巴
            (-225.0, 170.0, -135.0),     # 左眼角
            (225.0, 170.0, -135.0),      # 右眼角
            (-150.0, -150.0, -125.0),    # 左嘴角
            (150.0, -150.0, -125.0)      # 右嘴角
        ], dtype=np.float64)
        
        # 相机内参矩阵（假设）
        self.camera_matrix = np.array([
            [image_width, 0, image_width / 2],
            [0, image_width, image_height / 2],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # 畸变系数（假设无畸变）
        self.dist_coefficients = np.zeros((4, 1), dtype=np.float64)
        
        # MediaPipe Face Mesh 关键点索引
        # 对应于3D模型点的2D关键点索引
        self.KEYPOINT_INDICES = {
            'nose_tip': 1,      # 鼻尖
            'chin': 152,        # 下巴
            'left_eye_corner': 33,  # 左眼角
            'right_eye_corner': 263,  # 右眼角
            'left_mouth_corner': 61,  # 左嘴角
            'right_mouth_corner': 291  # 右嘴角
        }
        
    def get_2d_keypoints(self,
                         landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
        """
        从MediaPipe关键点中提取用于姿态估计的2D关键点
        
        参数:
            landmarks: 人脸关键点列表
            
        返回:
            2D关键点数组 (6, 2)
        """
        keypoints_2d = []
        
        for name, idx in self.KEYPOINT_INDICES.items():
            x = landmarks[idx][0] * self.image_width
            y = landmarks[idx][1] * self.image_height
            keypoints_2d.append([x, y])
            
        return np.array(keypoints_2d, dtype=np.float64)
    
    def estimate_pose(self,
                      landmarks: List[Tuple[float, float, float]]) -> Optional[Dict[str, float]]:
        """
        估计头部姿态
        
        参数:
            landmarks: 人脸关键点列表
            
        返回:
            包含姿态角度的字典 {'yaw': 偏航角, 'pitch': 俯仰角, 'roll': 翻滚角} 或 None
        """
        # 获取2D关键点
        keypoints_2d = self.get_2d_keypoints(landmarks)
        
        # 使用PnP算法估计姿态
        try:
            success, rotation_vector, translation_vector = cv2.solvePnP(
                self.face_model_3d,
                keypoints_2d,
                self.camera_matrix,
                self.dist_coefficients,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if not success:
                return None
            
            # 将旋转向量转换为旋转矩阵
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            
            # 计算欧拉角（yaw, pitch, roll）
            pose_angles = self._rotation_matrix_to_euler_angles(rotation_matrix)
            
            # 应用平滑
            smoothed_angles = self._smooth_pose(pose_angles)
            
            return {
                'yaw': smoothed_angles[0],    # 左右偏角
                'pitch': smoothed_angles[1],  # 上下倾角
                'roll': smoothed_angles[2]    # 翻滚角
            }
            
        except Exception as e:
            return None
    
    def update_pose_status(self, pose_angles: Optional[Dict[str, float]]) -> Tuple[bool, int]:
        """
        更新头部姿态状态
        
        参数:
            pose_angles: 姿态角度字典
            
        返回:
            (是否为异常姿态, 连续异常帧数)
        """
        if pose_angles is None:
            # 无法估计姿态，保持当前状态
            return self.is_abnormal_pose, self.abnormal_pose_frames
        
        # 检查是否为异常姿态
        is_abnormal = self._is_abnormal_pose(pose_angles)
        
        if is_abnormal:
            self.abnormal_pose_frames += 1
            self.is_abnormal_pose = self.abnormal_pose_frames >= self.consec_frames_threshold
        else:
            self.abnormal_pose_frames = 0
            self.is_abnormal_pose = False
        
        return self.is_abnormal_pose, self.abnormal_pose_frames
    
    def _is_abnormal_pose(self, pose_angles: Dict[str, float]) -> bool:
        """
        判断是否为异常姿态
        
        参数:
            pose_angles: 姿态角度字典
            
        返回:
            是否为异常姿态
        """
        yaw = abs(pose_angles['yaw'])
        pitch = pose_angles['pitch']  # 低头为正值，抬头为负值
        
        # 左右偏角超过阈值
        if yaw > self.yaw_threshold:
            return True
        
        # 低头角度超过阈值（驾驶员低头看手机等）
        if pitch > self.pitch_threshold:
            return True
        
        return False
    
    def get_pose_direction(self, pose_angles: Dict[str, float]) -> str:
        """
        获取头部朝向描述
        
        参数:
            pose_angles: 姿态角度字典
            
        返回:
            头部朝向描述字符串
        """
        yaw = pose_angles['yaw']
        pitch = pose_angles['pitch']
        
        directions = []
        
        # 水平方向
        if abs(yaw) < 10:
            directions.append("Forward")
        elif yaw > 0:
            directions.append("Looking Right")
        else:
            directions.append("Looking Left")
        
        # 垂直方向
        if abs(pitch) < 10:
            # 正常水平
            pass
        elif pitch > 0:
            directions.append("Looking Down")
        else:
            directions.append("Looking Up")
        
        return " & ".join(directions)
    
    def reset(self):
        """
        重置状态
        """
        self.abnormal_pose_frames = 0
        self.is_abnormal_pose = False
        self.pose_history.clear()
    
    def draw_pose_info(self,
                       image: np.ndarray,
                       pose_angles: Optional[Dict[str, float]],
                       is_abnormal: bool,
                       position: Tuple[int, int] = (10, 240)) -> np.ndarray:
        """
        在图像上绘制头部姿态信息
        
        参数:
            image: 输入图像
            pose_angles: 姿态角度字典
            is_abnormal: 是否为异常姿态
            position: 文本绘制位置
            
        返回:
            绘制了信息的图像
        """
        image_copy = image.copy()
        x, y = position
        
        if pose_angles is None:
            cv2.putText(image_copy, "Head Pose: Not Detected", (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            return image_copy
        
        yaw = pose_angles['yaw']
        pitch = pose_angles['pitch']
        roll = pose_angles['roll']
        
        # 绘制姿态角度
        cv2.putText(image_copy, f"Yaw: {yaw:.1f} deg", (x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image_copy, f"Pitch: {pitch:.1f} deg", (x, y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image_copy, f"Roll: {roll:.1f} deg", (x, y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制头部方向
        direction = self.get_pose_direction(pose_angles)
        cv2.putText(image_copy, f"Direction: {direction}", (x, y + 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制异常姿态警告
        if is_abnormal:
            cv2.putText(image_copy, "WARNING: Abnormal Head Pose!", (x, y + 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # 在脸部中心绘制3D坐标轴指示
        image_copy = self._draw_3d_axes(image_copy, pose_angles)
        
        return image_copy
    
    def _draw_3d_axes(self,
                      image: np.ndarray,
                      pose_angles: Dict[str, float],
                      center: Tuple[int, int] = None) -> np.ndarray:
        """
        在图像上绘制3D坐标轴指示头部方向
        
        参数:
            image: 输入图像
            pose_angles: 姿态角度字典
            center: 绘制中心（默认为图像中心）
            
        返回:
            绘制了坐标轴的图像
        """
        image_copy = image.copy()
        
        if center is None:
            h, w, _ = image_copy.shape
            center = (w // 2, h // 4)  # 在上半部分绘制
        
        # 坐标轴长度
        axis_length = 80
        
        # 从欧拉角重建旋转矩阵
        yaw = np.radians(pose_angles['yaw'])
        pitch = np.radians(pose_angles['pitch'])
        roll = np.radians(pose_angles['roll'])
        
        # 计算旋转矩阵（简化版本，仅用于可视化）
        # Yaw (Z轴旋转), Pitch (Y轴旋转), Roll (X轴旋转)
        R_yaw = np.array([
            [np.cos(yaw), 0, np.sin(yaw)],
            [0, 1, 0],
            [-np.sin(yaw), 0, np.cos(yaw)]
        ])
        
        R_pitch = np.array([
            [1, 0, 0],
            [0, np.cos(pitch), -np.sin(pitch)],
            [0, np.sin(pitch), np.cos(pitch)]
        ])
        
        R_roll = np.array([
            [np.cos(roll), -np.sin(roll), 0],
            [np.sin(roll), np.cos(roll), 0],
            [0, 0, 1]
        ])
        
        # 组合旋转矩阵
        rotation_matrix = R_roll @ R_pitch @ R_yaw
        
        # 定义3D坐标轴端点
        origin = np.array([0, 0, 0], dtype=np.float64)
        x_axis = np.array([axis_length, 0, 0], dtype=np.float64)  # X轴（红色，右）
        y_axis = np.array([0, -axis_length, 0], dtype=np.float64)  # Y轴（绿色，上）
        z_axis = np.array([0, 0, -axis_length], dtype=np.float64)  # Z轴（蓝色，前）
        
        # 应用旋转
        x_rotated = rotation_matrix @ x_axis
        y_rotated = rotation_matrix @ y_axis
        z_rotated = rotation_matrix @ z_axis
        
        # 投影到2D（忽略Z轴用于简化可视化）
        x_end = (int(center[0] + x_rotated[0]), int(center[1] + x_rotated[1]))
        y_end = (int(center[0] + y_rotated[0]), int(center[1] + y_rotated[1]))
        z_end = (int(center[0] + z_rotated[0]), int(center[1] + z_rotated[1]))
        
        # 绘制坐标轴
        cv2.line(image_copy, center, x_end, (0, 0, 255), 2)  # X轴 - 红色
        cv2.line(image_copy, center, y_end, (0, 255, 0), 2)  # Y轴 - 绿色
        cv2.line(image_copy, center, z_end, (255, 0, 0), 2)  # Z轴 - 蓝色
        
        # 添加标签
        cv2.putText(image_copy, "X", x_end, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(image_copy, "Y", y_end, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(image_copy, "Z", z_end, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        return image_copy
    
    def _rotation_matrix_to_euler_angles(self, R: np.ndarray) -> np.ndarray:
        """
        将旋转矩阵转换为欧拉角（yaw, pitch, roll）
        
        参数:
            R: 3x3旋转矩阵
            
        返回:
            欧拉角数组 [yaw, pitch, roll]（角度）
        """
        # 计算欧拉角
        # 假设旋转顺序为: Yaw (Z) -> Pitch (Y) -> Roll (X)
        
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        
        singular = sy < 1e-6
        
        if not singular:
            yaw = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            roll = np.arctan2(R[1, 0], R[0, 0])
        else:
            yaw = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            roll = 0
        
        # 转换为角度，并调整符号以符合直觉
        # Yaw: 正值表示向右偏，负值表示向左偏
        # Pitch: 正值表示向下看，负值表示向上看
        # Roll: 正值表示向右倾斜，负值表示向左倾斜
        
        yaw_deg = np.degrees(yaw)
        pitch_deg = np.degrees(pitch)
        roll_deg = np.degrees(roll)
        
        return np.array([yaw_deg, pitch_deg, roll_deg])
    
    def _smooth_pose(self, pose_angles: np.ndarray) -> np.ndarray:
        """
        平滑姿态角度（使用移动平均）
        
        参数:
            pose_angles: 当前姿态角度 [yaw, pitch, roll]
            
        返回:
            平滑后的姿态角度
        """
        self.pose_history.append(pose_angles.copy())
        
        if len(self.pose_history) == 1:
            return pose_angles
        
        # 计算移动平均
        history_array = np.array(self.pose_history)
        smoothed = np.mean(history_array, axis=0)
        
        return smoothed
    
    def _calculate_distance(self,
                           point1: Tuple[float, float, float],
                           point2: Tuple[float, float, float]) -> float:
        """
        计算两个关键点之间的欧氏距离（忽略z轴）
        
        参数:
            point1: 第一个点 (x, y, z)
            point2: 第二个点 (x, y, z)
            
        返回:
            两点之间的距离
        """
        x1, y1, _ = point1
        x2, y2, _ = point2
        
        distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        return distance
