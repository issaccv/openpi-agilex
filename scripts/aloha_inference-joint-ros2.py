#!/home/agilex/miniconda3/envs/aloha/bin/python
# -- coding: UTF-8
"""
#!/usr/bin/python3
"""

from contextlib import nullcontext
try:
    import torch
except ImportError:
    torch = None
import numpy as np
import os
import pickle
import argparse
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Header, String
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Image, CameraInfo
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
import threading
import traceback
import cv2
# from aloha_msgs.srv import StatusSrv, StatusSrvRequest, StatusSrvResponse
from functools import partial
try:
    from tf_transformations import quaternion_from_euler, euler_from_quaternion
except (ImportError, AttributeError):
    from scipy.spatial.transform import Rotation as _ScipyRotation

    def quaternion_from_euler(ai, aj, ak):
        return _ScipyRotation.from_euler('xyz', [ai, aj, ak]).as_quat()

    def euler_from_quaternion(quaternion):
        return _ScipyRotation.from_quat(quaternion).as_euler('xyz')
import sys
from scipy.spatial import geometric_slerp
try:
    import open3d as o3d
except ImportError:
    o3d = None
from sensor_msgs.msg import PointCloud2, PointField#, point_cloud2
from tf2_ros import Buffer, TransformListener
import math
import random
import time
from PIL import Image as PImage
import yaml


import dataclasses
import enum
import logging

# from openpi.policies import policy as _policy
# from openpi.policies import policy_config as _policy_config
# from openpi.training import config as _config
from openpi_client import websocket_client_policy, image_tools

# class EnvMode(enum.Enum):
#     """Supported environments."""

#     ALOHA = "pi0_aloha_lora"


# @dataclasses.dataclass
# class Checkpoint:
#     """Load a policy from a trained checkpoint."""

#     # Training config name (e.g., "pi0_aloha_sim").
#     config: str
#     # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
#     dir: str


# @dataclasses.dataclass
# class Default:
#     """Use the default policy for the given environment."""


# @dataclasses.dataclass
# class Args:
#     """Arguments for the serve_policy script."""

#     # Environment to serve the policy for. This is only used when serving default policies.
#     env: EnvMode = EnvMode.ALOHA

#     # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
#     # prompt.
#     default_prompt: str | None = None

#     # Port to serve the policy on.
#     port: int = 8000
#     # Record the policy's behavior for debugging.
#     record: bool = False

#     # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
#     policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# # Default checkpoints that should be used for each environment.
# DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
#     EnvMode.ALOHA: Checkpoint(
#         config="pi0_aloha_lora",
#         dir="/home/agilex/openpi-lunkai/checkpoints/pi0_aloha_lora/Fold_Clothes/15000",
#     )
# }


# def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
#     """Create a default policy for the given environment."""
#     if checkpoint := DEFAULT_CHECKPOINT.get(env):
#         return _policy_config.create_trained_policy(
#             _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
#         )
#     raise ValueError(f"Unsupported environment mode: {env}")


# def create_policy(args: Args) -> _policy.Policy:
#     """Create a policy from the given arguments."""
#     match args.policy:
#         case Checkpoint():
#             return _policy_config.create_trained_policy(
#                 _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
#             )
#         case Default():
#             return create_default_policy(args.env, default_prompt=args.default_prompt)

inference_thread = None
inference_lock = threading.Lock()
inference_actions = None
inference_timestep = None
inference_state = None
inference_error = None
inference_duration = None
inference_rpc_duration = None
inference_rtc_guided = False
inference_rtc_delay = None
inference_rtc_exec_horizon = None
pre_instruction = ""
pre_instruction_attention_vector = None
pre_instruction_input_ids = None

# RTC状态管理
pre_instruction_attention_mask = None

# RTC引导相关的全局变量
rtc_guidance_stats = {
    'total_chunks': 0,
    'guided_chunks': 0,
    'avg_continuity_error': 0.0,
    'avg_guidance_weight': 0.0
}


class BlockingDeque:
    def __init__(self):
        self.deque = deque()
        self.not_empty = threading.Condition()

    def append(self, item):
        with self.not_empty:
            self.deque.append(item)
            self.not_empty.notify()

    def popleft(self):
        with self.not_empty:
            while len(self.deque) == 0:
                self.not_empty.wait()
            item = self.deque.popleft()
        return item

    def left(self):
        with self.not_empty:
            while len(self.deque) == 0:
                self.not_empty.wait()
            item = self.deque[0]
            return item

    def right(self):
        with self.not_empty:
            while len(self.deque) == 0:
                self.not_empty.wait()
            item = self.deque[-1]
            return item

    def size(self):
        with self.not_empty:
            return len(self.deque)


def matrix_to_xyzrpy(matrix):
    x = matrix[0, 3]
    y = matrix[1, 3]
    z = matrix[2, 3]
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    pitch = math.asin(-matrix[2, 0])
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return [x, y, z, roll, pitch, yaw]


def create_transformation_matrix(x, y, z, roll, pitch, yaw):
    transformation_matrix = np.eye(4)
    A = np.cos(yaw)
    B = np.sin(yaw)
    C = np.cos(pitch)
    D = np.sin(pitch)
    E = np.cos(roll)
    F = np.sin(roll)
    DE = D * E
    DF = D * F
    transformation_matrix[0, 0] = A * C
    transformation_matrix[0, 1] = A * DF - B * E
    transformation_matrix[0, 2] = B * F + A * DE
    transformation_matrix[0, 3] = x
    transformation_matrix[1, 0] = B * C
    transformation_matrix[1, 1] = A * E + B * DF
    transformation_matrix[1, 2] = B * DE - A * F
    transformation_matrix[1, 3] = y
    transformation_matrix[2, 0] = -D
    transformation_matrix[2, 1] = C * F
    transformation_matrix[2, 2] = C * E
    transformation_matrix[2, 3] = z
    transformation_matrix[3, 0] = 0
    transformation_matrix[3, 1] = 0
    transformation_matrix[3, 2] = 0
    transformation_matrix[3, 3] = 1
    return transformation_matrix


def pose6d_to_matrix(pose: np.ndarray, use_row_pose6d: bool = False) -> np.ndarray:
    """
    将6D位姿转回4x4齐次变换矩阵
    
    Args:
        pose: [9,] 位姿向量 (3个平移 + 6个旋转)
              格式取决于 USE_ROW_POSE6D:
              - True:  [x, y, z, r00, r01, r10, r11, r20, r21] (按行)
              - False: [x, y, z, r00, r10, r20, r01, r11, r21] (按列)
        
    Returns:
        matrix: [4, 4] 齐次变换矩阵
    """
    assert pose.shape == (9,), "位姿必须是9维向量"
    
    # 1. 提取平移和旋转6D
    translation = pose[:3]  # [x, y, z]
    rot6d_flat = pose[3:]  # [6,]
    
    # 2. 根据格式重建旋转矩阵
    # 注意：无论哪种格式，都需要重建为两个3D列向量，然后叉乘得到第三列
    if use_row_pose6d:
        # 按行展平格式: [r00, r01, r10, r11, r20, r21]
        # 先重组为 (3, 2)，然后按列提取
        rot6d = rot6d_flat.reshape(3, 2)  # [[r00, r01], [r10, r11], [r20, r21]]
        col0 = rot6d[:, 0]  # [r00, r10, r20] - 第一列
        col1 = rot6d[:, 1]  # [r01, r11, r21] - 第二列
    else:
        # 按列展平格式: [r00, r10, r20, r01, r11, r21]
        # 先重组为 (2, 3)，然后转置再按列提取
        rot6d = rot6d_flat.reshape(2, 3)  # [[r00, r10, r20], [r01, r11, r21]]
        col0 = rot6d[0, :]  # [r00, r10, r20] - 第一列
        col1 = rot6d[1, :]  # [r01, r11, r21] - 第二列
    
    # 通过叉乘计算第三列（对两种格式都一样）
    col2 = np.cross(col0, col1)
    
    # 确保正交性（数值稳定性）
    col1 = np.cross(col2, col0)  # 重新正交化
    
    # 归一化
    col0 = col0 / np.linalg.norm(col0)
    col1 = col1 / np.linalg.norm(col1)
    col2 = col2 / np.linalg.norm(col2)
    
    # 组装旋转矩阵
    rotation_matrix = np.stack([col0, col1, col2], axis=1)  # [3, 3]
    
    # 3. 构建4x4矩阵
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_matrix
    matrix[:3, 3] = translation
    
    return matrix

def matrix_to_pose6d(matrix: np.ndarray, use_row_pose6d: bool = False) -> np.ndarray:
    """
    从4x4齐次变换矩阵提取6D位姿
    
    Args:
        matrix: [4, 4] 齐次变换矩阵
        
    Returns:
        pose: [9,] 6D位姿向量 (3个平移 + 6个旋转)
              格式取决于 USE_ROW_POSE6D:
              - True:  [x, y, z, r00, r01, r10, r11, r20, r21] (旋转矩阵前两行)
              - False: [x, y, z, r00, r10, r20, r01, r11, r21] (旋转矩阵前两列)
    """
    # 1. 提取平移
    translation = matrix[:3, 3]  # [x, y, z]
    
    # 2. 提取旋转矩阵并转换为6D表示
    rotation_matrix = matrix[:3, :3]
    
    if use_row_pose6d:
        # 按行取: 前两列按行展平
        # [[r00, r01, r02],     取前两列 →  [[r00, r01],
        #  [r10, r11, r12],                   [r10, r11],
        #  [r20, r21, r22]]                   [r20, r21]]
        # 按行展平 → [r00, r01, r10, r11, r20, r21]
        rotation_6d = rotation_matrix[:, :2].reshape(-1)  # [6,]
    else:
        # 按列取: 前两列按列展平
        # [[r00, r01, r02],     取前两列 →  [[r00, r01],
        #  [r10, r11, r12],                   [r10, r11],
        #  [r20, r21, r22]]                   [r20, r21]]
        # 转置后按行展平 → [r00, r10, r20, r01, r11, r21]
        rotation_6d = rotation_matrix[:, :2].T.reshape(-1)  # [6,]
    
    # 3. 组合
    pose_6d = np.concatenate([translation, rotation_6d])  # [9,]
    return pose_6d


def depth_to_color_projection(depth_image, color_intrinsics, depth_intrinsics, extrinsics):
    # 获取深度图像的宽度和高度
    depth_height, depth_width = depth_image.shape[:2]

    # 创建网格坐标
    u, v = np.meshgrid(np.arange(depth_width), np.arange(depth_height))
    u = u.flatten()
    v = v.flatten()
    depth_values = depth_image.flatten()

    # 将像素坐标转换为齐次坐标
    depth_points = np.vstack((u, v, np.ones_like(u)))

    # 将深度图像中的点转换到深度相机坐标系
    X_depth = np.linalg.inv(depth_intrinsics) @ depth_points

    # 将深度相机坐标系中的点转换到彩色相机坐标系
    X_color = extrinsics @ np.vstack((X_depth, np.ones((1, X_depth.shape[1]))))

    # 将彩色相机坐标系中的点投影到彩色图像平面
    x_color = (color_intrinsics[0, 0] * (X_color[0, :] / X_color[2, :]) + color_intrinsics[0, 2]).round().astype(int)
    y_color = (color_intrinsics[1, 1] * (X_color[1, :] / X_color[2, :]) + color_intrinsics[1, 2]).round().astype(int)

    # 创建对齐后的深度图像
    aligned_depth = np.zeros_like(depth_image)

    # 将投影后的点存储到对齐后的深度图像中
    valid_indices = (x_color >= 0) & (x_color < depth_image.shape[1]) & (y_color >= 0) & (y_color < depth_image.shape[0])
    aligned_depth[y_color[valid_indices], x_color[valid_indices]] = depth_values[valid_indices]

    return aligned_depth


def color_depth_to_point_cloud(color_image, depth_image, color_intrinsic, depth_intrinsic, color_extrinsic, depth_extrinsic):
    if not np.array_equal(color_extrinsic, depth_extrinsic):
        depth_image = depth_to_color_projection(depth_image, color_intrinsic, depth_intrinsic, np.dot(np.linalg.inv(color_extrinsic), depth_extrinsic))
        # 相机内参矩阵
        fx, fy = color_intrinsic[0][0], color_intrinsic[1][1]
        cx, cy = color_intrinsic[0][2], color_intrinsic[1][2]
    else:
        # 相机内参矩阵
        fx, fy = depth_intrinsic[0][0], depth_intrinsic[1][1]
        cx, cy = depth_intrinsic[0][2], depth_intrinsic[1][2]
    # 获取图像的宽度和高度
    height, width = depth_image.shape

    u, v = np.meshgrid(np.arange(width), np.arange(height))
    u = u.astype(np.float32)
    v = v.astype(np.float32)
    z = depth_image.astype(np.float32) / 1000.0  # 将深度图像转换为米

    # 计算 3D 坐标
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # 提取 color 颜色值
    b = color_image[..., 0].astype(np.float32)
    g = color_image[..., 1].astype(np.float32)
    r = color_image[..., 2].astype(np.float32)

    # 合并为点云
    point_cloud = np.stack((x, y, z, r, g, b), axis=-1)

    # 跳过深度为零的点
    valid_mask = z > 0.0
    point_cloud = point_cloud[valid_mask]

    return point_cloud


def _hwc_to_chw(img: np.ndarray) -> np.ndarray:
    return np.transpose(img, (2, 0, 1))


def _chw_to_hwc(img: np.ndarray) -> np.ndarray:
    return np.transpose(img, (1, 2, 0))


def get_camera_color(camera_names, history_num, camera_color, pad_to_1280x720=False):
    colorss = []
    for cam_name in camera_names:
        colors = []
        for i in range(history_num):
            color = camera_color[cam_name][i]
            if pad_to_1280x720:
                default_width = 1280
                default_height = 720
                camera_width = color.shape[1]
                camera_height = color.shape[0]
                width_diff = default_width - camera_width
                height_diff = default_height - camera_height
                if width_diff < 0:
                    clip_width = abs(width_diff) // 2
                    color = color[:, clip_width:clip_width + default_width]
                elif width_diff > 0:
                    add_width = width_diff // 2
                    top, bottom, left, right = 0, 0, add_width, add_width
                    color = cv2.copyMakeBorder(color, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
                if height_diff < 0:
                    clip_height = abs(height_diff) // 2
                    color = color[clip_height:clip_height + default_height, :]
                elif height_diff > 0:
                    add_height = height_diff // 2
                    top, bottom, left, right = add_height, add_height, 0, 0
                    color = cv2.copyMakeBorder(color, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
            color = _hwc_to_chw(color)
            colors.append(color)
        colorss.append(np.stack(colors, axis=0))
    colorss = np.stack(colorss, axis=0)
    colorss = colorss.astype(np.float32)[np.newaxis, :]
    return colorss  # b, num_camera, num_history, c, h, w


def get_camera_depth(camera_names, history_num, camera_depth):
    depthss = []
    for cam_name in camera_names:
        depths = []
        for i in range(history_num):
            depth = camera_depth[cam_name][i]
            default_width = 640
            default_height = 480
            camera_width = depth.shape[1]
            camera_height = depth.shape[0]
            width_diff = default_width - camera_width
            height_diff = default_height - camera_height
            if width_diff < 0:
                clip_width = abs(width_diff) // 2
                depth = depth[:, clip_width:clip_width + default_width]
            elif width_diff > 0:
                add_width = width_diff // 2
                top, bottom, left, right = 0, 0, add_width, add_width
                depth = cv2.copyMakeBorder(depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
            if height_diff < 0:
                clip_height = abs(height_diff) // 2
                depth = depth[clip_height:clip_height + default_height, :]
            elif height_diff > 0:
                add_height = height_diff // 2
                top, bottom, left, right = add_height, add_height, 0, 0
                depth = cv2.copyMakeBorder(depth, top, bottom, left, right, cv2.BORDER_CONSTANT,value=0)
            depths.append(depth)
        depthss.append(np.stack(depths, axis=0))
    depthss = np.stack(depthss, axis=0)
    depthss = depthss.astype(np.float32)[np.newaxis, :]
    return depthss  # b, num_camera, num_history, h, w


def get_camera_point_cloud(camera_names, history_num, voxel_size, use_farthest_point_down_sample,
                           point_num, use_camera_point_cloud_rgb,
                           camera_point_cloud, color_extrinsics, point_cloud_extrinsics):
    if o3d is None:
        raise ImportError("open3d is required when use_camera_point_cloud is enabled")
    camera_point_cloudss = []
    for cam_id, cam_name in enumerate(camera_names):
        camera_point_clouds = []
        for i in range(history_num):
            pc = camera_point_cloud[cam_name][i]

            if voxel_size != 0:
                condition = pc[:, 2] < 2
                pc = pc[condition, :]
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pc[:, :3].astype(np.float64))
                if pc.shape[1] != 6:
                    rgbs = pc[:, 3].view(np.uint32)
                    # rgbs = pc[:, 3].view(np.uint64)
                    r = (np.right_shift(rgbs, 16) % 256)[:, np.newaxis]
                    g = (np.right_shift(rgbs, 8) % 256)[:, np.newaxis]
                    b = (rgbs % 256)[:, np.newaxis]
                    r_g_b = np.concatenate([r, g, b], axis=-1)
                    pcd.colors = o3d.utility.Vector3dVector(r_g_b.astype(np.float64))
                else:
                    pcd.colors = o3d.utility.Vector3dVector(pc[:, 3:].astype(np.float64))

                downsampled_cloud = pcd.voxel_down_sample(voxel_size)
                if use_farthest_point_down_sample and len(downsampled_cloud.points) > point_num:
                    downsampled_cloud = downsampled_cloud.farthest_point_down_sample(point_num)

                pc = np.concatenate([downsampled_cloud.points, downsampled_cloud.colors], axis=-1)
                if pc.shape[0] > point_num:
                    idxs = np.random.choice(pc.shape[0], point_num, replace=False)
                    pc = pc[idxs]
                elif pc.shape[0] < point_num:
                    if pc.shape[0] == 0:
                        pc = np.zeros([1, 4], dtype=np.float32)
                    idxs1 = np.arange(pc.shape[0])
                    idxs2 = np.random.choice(pc.shape[0], point_num - pc.shape[0], replace=True)
                    idxs = np.concatenate([idxs1, idxs2], axis=0)
                    pc = pc[idxs]
            else:
                condition = pc[:, 2] < 2
                pc = pc[condition, :]
                if pc.shape[0] >= point_num:
                    idxs = np.random.choice(pc.shape[0], point_num, replace=False)
                elif pc.shape[0] < point_num:
                    idxs1 = np.arange(pc.shape[0])
                    idxs2 = np.random.choice(pc.shape[0], point_num - pc.shape[0], replace=True)
                    idxs = np.concatenate([idxs1, idxs2], axis=0)
                if pc.shape[1] != 6:
                    # rgbs = pc[idxs][:, 3].view(np.uint64)
                    rgbs = pc[idxs][:, 3].view(np.uint32)
                    r = (np.right_shift(rgbs, 16) % 256)[:, np.newaxis]
                    g = (np.right_shift(rgbs, 8) % 256)[:, np.newaxis]
                    b = (rgbs % 256)[:, np.newaxis]
                    r_g_b = np.concatenate([r, g, b], axis=-1)
                    pc = np.concatenate([pc[idxs][:, :3], r_g_b], axis=-1)
                else:
                    pc = pc[idxs]

            if not np.array_equal(color_extrinsics[cam_id], point_cloud_extrinsics[cam_id]):
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pc[:, :3])
                pc[:, 3:] = pc[:, 3:] / 255
                pcd.colors = o3d.utility.Vector3dVector(pc[:, 3:])
                pcd.transform(np.dot(np.linalg.inv(color_extrinsics[cam_id]), point_cloud_extrinsics[cam_id]))
                pcd.colors = o3d.utility.Vector3dVector(
                    (np.asarray(pcd.colors) * 255).astype(np.float64))
                pc = np.concatenate([pcd.points, pcd.colors], axis=-1)

            index = 6 if use_camera_point_cloud_rgb else 3
            camera_point_clouds.append(pc[:, :index])
        camera_point_cloudss.append(np.stack(camera_point_clouds, axis=0))
    camera_point_cloudss = camera_point_cloudss.astype(np.float32)[np.newaxis, :]
    return camera_point_cloudss  # b, num_camera, num_history, point_num, 6 or 3


def point_cloud_to_numpy(point_cloud):
    dtype_list = []
    for field in point_cloud.fields:
        if field.datatype == PointField.FLOAT32:
            dtype_list.append((field.name, np.float32))
        elif field.datatype == PointField.UINT32:
            dtype_list.append((field.name, np.uint32))
        elif field.datatype == PointField.UINT8:
            dtype_list.append((field.name, np.uint8))
    # Create a numpy array using the built dtype_list
    cloud_arr = np.frombuffer(point_cloud.data, dtype=np.dtype(dtype_list))
    # Extract x, y, z and rgb values
    x = cloud_arr['x']
    y = cloud_arr['y']
    z = cloud_arr['z']
    rgb = cloud_arr['rgb']#.view(np.uint32)
    pc_array = np.vstack([x, y, z, rgb]).T
    return pc_array


def print_rtc_guidance_summary():
    """打印RTC引导的统计摘要"""
    stats = rtc_guidance_stats
    if stats['total_chunks'] > 0:
        guidance_rate = stats['guided_chunks'] / stats['total_chunks'] * 100
        print(f"\n=== RTC Guidance Summary ===")
        print(f"Total chunks: {stats['total_chunks']}")
        print(f"Guided chunks: {stats['guided_chunks']} ({guidance_rate:.1f}%)")
        print(f"============================\n")


def make_policy(args):
    # policy = create_policy(tyro.cli(Args))
    print("make policy")
    policy = websocket_client_policy.WebsocketClientPolicy(host=args.policy_server_host, port=args.policy_server_port)
    print(f"Connected to policy server at {args.policy_server_host}:{args.policy_server_port}")
    
    # 显示RTC配置状态 
    if args.use_rtc_guidance:
        delay_str = str(args.rtc_inference_delay) if args.rtc_inference_delay > 0 else "auto"
        exec_str = (
            str(args.rtc_execute_horizon)
            if args.rtc_execute_horizon > 0
            else f"auto (pos_lookahead_step={args.pos_lookahead_step})"
        )
        print(f"RTC enabled - delay: {delay_str}, execute_horizon: {exec_str}")
        print(f"RTC ensemble_k: {args.temporal_ensemble_k}, chunk_blend_steps: {args.chunk_blend_steps}, max_joint_delta: {args.max_joint_delta}")
        print("Note: RTC guidance runs on the policy server")
    else:
        print("RTC disabled - using standard inference")
    
    print("make policy done")
    return policy


def inference_process(
    args,
    t,
    ros_operator,
    policy,
    rtc_prev_chunk=None,
    rtc_executed_steps=0,
    rtc_delay=None,
    rtc_exec_horizon=None,
):
    global inference_lock
    global inference_actions
    global inference_timestep
    global inference_state
    global inference_error
    global inference_duration
    global inference_rpc_duration
    global inference_rtc_guided
    global inference_rtc_delay
    global inference_rtc_exec_horizon
    global pre_instruction
    global pre_instruction_attention_vector
    global pre_instruction_input_ids
    global pre_instruction_attention_mask
    infer_t0 = time.perf_counter()
    with inference_lock:
        inference_error = None
    bridge = CvBridge()

    (instruction,
     camera_colors, camera_depths, camera_point_clouds,
     arm_joint_states, arm_end_poses,  robot_base_vels, last_ctrl_arm_end_poses) = ros_operator.get_frame()

    camera_color_dict = {}
    camera_color = None
    camera_depth_dict = {}
    camera_depth = None
    camera_point_cloud_dict = {}
    camera_point_cloud = None
    for j in range(len(args.camera_color_names)):
        camera_color_dict[args.camera_color_names[j]] = [bridge.imgmsg_to_cv2(camera_colors[i][j], 'rgb8') for i in range(args.obs_history_num)]
    if args.use_camera_color:
        camera_color = get_camera_color(
            args.camera_color_names,
            args.obs_history_num,
            camera_color_dict,
            pad_to_1280x720=args.pad_to_1280x720,
        )  # b, num_camera, history, c, h, w

    if args.use_camera_color_depth_to_point_cloud or args.use_camera_depth:
        for j in range(len(args.camera_depth_names)):
            if np.array_equal(ros_operator.get_camera_color_extrinsic(j), ros_operator.get_camera_depth_extrinsic(j)):
                camera_depth_dict[args.camera_depth_names[j]] = [bridge.imgmsg_to_cv2(camera_depths[i][j], 'passthrough') for i in range(args.obs_history_num)]
            else:
                camera_depth_dict[args.camera_depth_names[j]] = [depth_to_color_projection(bridge.imgmsg_to_cv2(camera_depths[i][j], 'passthrough'),
                                                                                            ros_operator.get_camera_color_intrinsic(j), ros_operator.get_camera_depth_intrinsic(j),
                                                                                            np.dot(np.linalg.inv(ros_operator.get_camera_color_extrinsic(j)), ros_operator.get_camera_depth_extrinsic(j))) for i in range(args.obs_history_num)]
        if args.use_camera_depth:
            camera_depth = get_camera_depth(args.camera_depth_names, args.obs_history_num, camera_depth_dict)  # b, num_camera, num_history, h, w

        color_extrinsics = []
        point_cloud_extrinsics = []
        if args.use_camera_point_cloud:
            if not args.use_camera_color_depth_to_point_cloud:
                for j in range(len(args.camera_point_cloud_names)):
                    camera_point_cloud_dict[args.camera_point_cloud_names[j]] = [point_cloud_to_numpy(camera_point_clouds[i][j]) for i in range(args.obs_history_num)]
                    color_extrinsics.append(ros_operator.get_camera_color_extrinsic(j))
                    point_cloud_extrinsics.append(ros_operator.get_camera_point_cloud_extrinsic(j))
            else:
                for j in range(len(args.camera_point_cloud_names)):
                    color_intrinsic = ros_operator.get_camera_color_intrinsic(j)
                    depth_intrinsic = ros_operator.get_camera_color_intrinsic(j)
                    color_extrinsic = ros_operator.get_camera_color_extrinsic(j)
                    depth_extrinsic = ros_operator.get_camera_color_extrinsic(j)
                    color_extrinsics.append(color_extrinsic)
                    point_cloud_extrinsics.append(depth_extrinsic)
                    camera_point_cloud_dict[args.camera_point_cloud_names[j]] = [color_depth_to_point_cloud(camera_color_dict[args.camera_color_names[j]][i], camera_depth_dict[args.camera_depth_names[j]][i],
                                                                                                            color_intrinsic, depth_intrinsic,
                                                                                                            color_extrinsic, depth_extrinsic) for i in range(args.obs_history_num)]
            camera_point_cloud = get_camera_point_cloud(args.camera_point_cloud_names, args.obs_history_num,
                                                        args.camera_point_cloud_voxel_size, args.use_farthest_point_down_sample,
                                                        args.camera_point_cloud_point_num,
                                                        args.use_camera_point_cloud_rgb, camera_point_cloud_dict, 
                                                        color_extrinsics, point_cloud_extrinsics)  # b, num_camera, num_history, point_num, 6 or 3

    robot_state = []
    if args.use_arm_joint_state % 2 == 1:
        qpos_joint_state = [np.concatenate([np.array(arm_joint_states[i][j].position) for j in range(len(args.arm_joint_state_names))], axis=0)[np.newaxis, :] for i in range(args.obs_history_num)]
        qpos_joint_state = np.concatenate(qpos_joint_state, axis=0)  # obs_history_num, num_arm * 7
        robot_state.append(qpos_joint_state)
    if args.use_arm_end_pose % 2 == 1:
        qpos_end_pose = [np.concatenate(
            [np.array([arm_end_poses[i][j].pose.position.x, arm_end_poses[i][j].pose.position.y, arm_end_poses[i][j].pose.position.z,
                        arm_end_poses[i][j].pose.orientation.x, arm_end_poses[i][j].pose.orientation.y, arm_end_poses[i][j].pose.orientation.z, arm_end_poses[i][j].pose.orientation.w])
                for j in range(len(args.arm_end_pose_names))],
            axis=0)[np.newaxis, :] for i in range(args.obs_history_num)]
        qpos_end_pose = np.concatenate(qpos_end_pose, axis=0)  # obs_history_num, num_arm * 7
        if last_ctrl_arm_end_poses is not None:
            qpos_end_pose = np.concatenate((np.array(last_ctrl_arm_end_poses[0][0][:7]), np.array(last_ctrl_arm_end_poses[0][1][:7])), axis=-1)[np.newaxis, :]
        if args.use_arm_end_pose_incre:
            for i in range(qpos_end_pose.shape[0]):
                for j in range(len(args.arm_end_pose_names)):
                    world_base_matrix = create_transformation_matrix(args.arm_base_link_in_world[j][0], args.arm_base_link_in_world[j][1], args.arm_base_link_in_world[j][2],
                                                                        args.arm_base_link_in_world[j][3], args.arm_base_link_in_world[j][4], args.arm_base_link_in_world[j][5])
                    end_pose_matrix = create_transformation_matrix(qpos_end_pose[i][j*args.arm_end_pose_dim+0], qpos_end_pose[i][j*args.arm_end_pose_dim+1], qpos_end_pose[i][j*args.arm_end_pose_dim+2],
                                                                    qpos_end_pose[i][j*args.arm_end_pose_dim+3], qpos_end_pose[i][j*args.arm_end_pose_dim+4], qpos_end_pose[i][j*args.arm_end_pose_dim+5])
                    xyzrpy = matrix_to_xyzrpy(np.dot(world_base_matrix, end_pose_matrix))
                    qpos_end_pose[i][j * args.arm_end_pose_dim + 0] = xyzrpy[0]
                    qpos_end_pose[i][j * args.arm_end_pose_dim + 1] = xyzrpy[1]
                    qpos_end_pose[i][j * args.arm_end_pose_dim + 2] = xyzrpy[2]
                    qpos_end_pose[i][j * args.arm_end_pose_dim + 3] = xyzrpy[3]
                    qpos_end_pose[i][j * args.arm_end_pose_dim + 4] = xyzrpy[4]
                    qpos_end_pose[i][j * args.arm_end_pose_dim + 5] = xyzrpy[5]
        
        if args.use_pose6d:
            qpos_end_pose_new = np.zeros((qpos_end_pose.shape[0], len(args.arm_end_pose_names) * 10))
            for i in range(qpos_end_pose.shape[0]):
                for j in range(len(args.arm_end_pose_names)):
                    end_pose_matrix = create_transformation_matrix(qpos_end_pose[i][j*args.arm_end_pose_dim+0], qpos_end_pose[i][j*args.arm_end_pose_dim+1], qpos_end_pose[i][j*args.arm_end_pose_dim+2],
                                                                    qpos_end_pose[i][j*args.arm_end_pose_dim+3], qpos_end_pose[i][j*args.arm_end_pose_dim+4], qpos_end_pose[i][j*args.arm_end_pose_dim+5])
                    pose6d = matrix_to_pose6d(end_pose_matrix, args.use_row_pose6d)
                    qpos_end_pose_new[i][j * 10 + 0] = pose6d[0]
                    qpos_end_pose_new[i][j * 10 + 1] = pose6d[1]
                    qpos_end_pose_new[i][j * 10 + 2] = pose6d[2]
                    qpos_end_pose_new[i][j * 10 + 3] = pose6d[3]
                    qpos_end_pose_new[i][j * 10 + 4] = pose6d[4]
                    qpos_end_pose_new[i][j * 10 + 5] = pose6d[5]
                    qpos_end_pose_new[i][j * 10 + 6] = pose6d[6]
                    qpos_end_pose_new[i][j * 10 + 7] = pose6d[7]
                    qpos_end_pose_new[i][j * 10 + 8] = pose6d[8]
                    qpos_end_pose_new[i][j * 10 + 9] = qpos_end_pose[i][(j + 1) * args.arm_end_pose_dim - 1]
            qpos_end_pose = qpos_end_pose_new.copy()
        
        robot_state.append(qpos_end_pose)
    if args.use_robot_base % 2 == 1:
        qpos_robot_base = [np.array([robot_base_vels[i][0].twist.twist.linear.x,
                                        robot_base_vels[i][0].twist.twist.linear.y,
                                        robot_base_vels[i][0].twist.twist.angular.z])[np.newaxis, :]
                            for i in range(args.obs_history_num)]
        qpos_robot_base = np.concatenate(qpos_robot_base, axis=0)  # obs_history_num, 3
        robot_state.append(qpos_robot_base)
    robot_state = np.concatenate(robot_state, axis=-1)[np.newaxis, :]  # b, obs_history_num, n
    
    # ── build final observation dict ─────────────────────────────────────────────
    RENDER_H, RENDER_W = 224, 224
    name_map = {
        "front": "base_0_rgb",
        "left" : "left_wrist_0_rgb",
        "right": "right_wrist_0_rgb",
    }
    images = {}
    
    for cam_idx, cam_name in enumerate(args.camera_color_names):        # ['left','front','right']
        # TODO: merge the following operations into the `get_camera_color' function.
        # extract CHW tensor  (3,480,640) float32 0-255 → numpy HWC uint8 resized 224×224 → back to CHW
        img_chw = camera_color[0, cam_idx, 0].astype(np.uint8)
        img_hwc = _chw_to_hwc(img_chw)
        img_hwc = image_tools.resize_with_pad(img_hwc, RENDER_H, RENDER_W)
        img_chw = _hwc_to_chw(img_hwc)
        images[name_map[cam_name]] = img_chw

    observation = {
        "state" : robot_state[0, 0],   # (14,)
        "images": images,                                    # three 3×224×224 arrays
        "prompt": 'null'
    }
    if instruction != 'null':
        observation['prompt'] = instruction

    # Normalize gripper dims 6 and 13 in state to [0, 1] (1=closed, 0=open, flip=True)
    # observation["state"] = normalize_gripper_dims(observation["state"], dims=[6, 13], original_min=0.0, original_max=0.08, new_min=0.0, new_max=1.0, flip=True)

    try:
        # RTC推理或标准推理
        rpc_t0 = time.perf_counter()
        used_rtc_guidance = False
        if args.use_rtc_guidance and rtc_prev_chunk is not None:
            # 使用RTC引导推理（使用主线程传入的线程安全快照）
            action_pred = policy.infer_with_rtc_guidance(
                observation,
                rtc_prev_chunk,
                executed_steps=rtc_executed_steps,
                inference_delay=rtc_delay,
                execute_horizon=rtc_exec_horizon,
            )
            used_rtc_guidance = True
        else:
            # 标准推理
            action_pred = policy.infer(observation)
            if args.use_rtc_guidance:
                print("RTC First Inference (no guidance)", flush=True)
        rpc_dur = time.perf_counter() - rpc_t0
            
        action = action_pred['actions']
        action = action.copy()
        
        # action = tree.map_structure(lambda x: x[:args.chunk_size, ...], action_pred)['actions']  # NOTE: has been revised to fit for the pi0 model
        # NOTE: since the actual robot gripper requires a scope [0, 0.08], we need to normalize our action output into this.
        # action = normalize_gripper_dims(action, dims=[6, 13], original_min=0.0, original_max=1.0, new_min=0.0, new_max=0.08, flip=True)

        if args.use_arm_end_pose > 1:
            if args.use_pose6d:
                action_new = np.zeros((action.shape[0], len(args.arm_end_pose_names) * args.arm_end_pose_dim))
                for i in range(action.shape[0]):
                    for j in range(len(args.arm_end_pose_names)):
                        action_new[i][(j + 1) * args.arm_end_pose_dim - 1] = action[i][(j + 1) * 10 - 1]
                        xyzrpy = matrix_to_xyzrpy(pose6d_to_matrix(action[i][j*10+0:j*10+9], args.use_row_pose6d))
                        action_new[i][j*args.arm_end_pose_dim+0] = xyzrpy[0]
                        action_new[i][j*args.arm_end_pose_dim+1] = xyzrpy[1]
                        action_new[i][j*args.arm_end_pose_dim+2] = xyzrpy[2]
                        action_new[i][j*args.arm_end_pose_dim+3] = xyzrpy[3]
                        action_new[i][j*args.arm_end_pose_dim+4] = xyzrpy[4]
                        action_new[i][j*args.arm_end_pose_dim+5] = xyzrpy[5]
                action = action_new.copy()
            if args.use_arm_end_pose_incre:
                for i in range(action.shape[0]):
                    for j in range(len(args.arm_end_pose_names)):
                        world_base_matrix = create_transformation_matrix(args.arm_base_link_in_world[j][0], args.arm_base_link_in_world[j][1], args.arm_base_link_in_world[j][2],
                                                                            args.arm_base_link_in_world[j][3], args.arm_base_link_in_world[j][4], args.arm_base_link_in_world[j][5])
                        world_base_matrix_inv = np.linalg.inv(world_base_matrix)
                        end_pose_matrix = create_transformation_matrix(action[i][j*args.arm_end_pose_dim+0], action[i][j*args.arm_end_pose_dim+1], action[i][j*args.arm_end_pose_dim+2],
                                                                        action[i][j*args.arm_end_pose_dim+3], action[i][j*args.arm_end_pose_dim+4], action[i][j*args.arm_end_pose_dim+5])
                        end_pose_matrix = np.dot(world_base_matrix_inv, end_pose_matrix)
                        xyzrpy = matrix_to_xyzrpy(end_pose_matrix)
                        action[i][j * args.arm_end_pose_dim + 0] = xyzrpy[0]
                        action[i][j * args.arm_end_pose_dim + 1] = xyzrpy[1]
                        action[i][j * args.arm_end_pose_dim + 2] = xyzrpy[2]
                        action[i][j * args.arm_end_pose_dim + 3] = xyzrpy[3]
                        action[i][j * args.arm_end_pose_dim + 4] = xyzrpy[4]
                        action[i][j * args.arm_end_pose_dim + 5] = xyzrpy[5]

        infer_dur = time.perf_counter() - infer_t0
        with inference_lock:
            inference_actions = action[np.newaxis, :]  # 1, chunk_size, action_dim
            inference_timestep = t
            inference_state = robot_state[0, 0].copy()
            inference_duration = infer_dur
            inference_rpc_duration = rpc_dur
            inference_rtc_guided = used_rtc_guidance
            inference_rtc_delay = rtc_delay
            inference_rtc_exec_horizon = rtc_exec_horizon
    except Exception as exc:
        traceback.print_exc()
        with inference_lock:
            inference_error = exc
        return


class RosOperator(Node):
    def __init__(self, args):
        super().__init__('inference')
        self.args = args
        self.bridge = CvBridge()

        # 创建共享的TF buffer和listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.instruction = args.instruction
        self.camera_color_deques = [BlockingDeque() for _ in range(len(args.camera_color_names))]
        self.camera_depth_deques = [BlockingDeque() for _ in range(len(args.camera_depth_names))]
        self.camera_point_cloud_deques = [BlockingDeque() for _ in range(len(args.camera_point_cloud_names))]
        self.arm_joint_state_deques = [BlockingDeque() for _ in range(len(args.arm_joint_state_names))]
        self.arm_end_pose_deques = [BlockingDeque() for _ in range(len(args.arm_end_pose_names))]
        self.robot_base_vel_deques = [BlockingDeque() for _ in range(len(args.robot_base_vel_names))]

        self.camera_color_intrinsics = [None for _ in range(len(self.args.camera_color_names))]
        self.camera_depth_intrinsics = [None for _ in range(len(self.args.camera_depth_names))]
        self.camera_point_cloud_intrinsics = [None for _ in range(len(self.args.camera_point_cloud_names))]
        self.camera_color_extrinsics = [None for _ in range(len(self.args.camera_color_names))]
        self.camera_depth_extrinsics = [None for _ in range(len(self.args.camera_depth_names))]
        self.camera_point_cloud_extrinsics = [None for _ in range(len(self.args.camera_point_cloud_names))]

        self.all_config_exist = False

        self.camera_color_history_list = []
        self.camera_depth_history_list = []
        self.camera_point_cloud_history_list = []
        self.arm_joint_state_history_list = []
        self.arm_end_pose_history_list = []
        self.robot_base_vel_history_list = []

        self.instruction_subscriber = self.create_subscription(String, self.args.instruction_topic, self.instruction_callback, 1)
        self.camera_color_subscriber = [self.create_subscription(Image, self.args.camera_color_topics[i], partial(self.camera_color_callback, i), qos_profile_sensor_data) for i in range(len(self.args.camera_color_names))]
        self.camera_depth_subscriber = [self.create_subscription(Image, self.args.camera_depth_topics[i], partial(self.camera_depth_callback, i), qos_profile_sensor_data) for i in range(len(self.args.camera_depth_names))]
        self.camera_point_cloud_subscriber = [self.create_subscription(PointCloud2, self.args.camera_point_cloud_topics[i], partial(self.camera_point_cloud_callback, i), qos_profile_sensor_data) for i in range(len(self.args.camera_point_cloud_names))]
        self.arm_joint_state_subscriber = [self.create_subscription(JointState, self.args.arm_joint_state_topics[i], partial(self.arm_joint_state_callback, i), qos_profile_sensor_data) for i in range(len(self.args.arm_joint_state_names))]
        self.arm_end_pose_subscriber = [self.create_subscription(PoseStamped, self.args.arm_end_pose_topics[i], partial(self.arm_end_pose_callback, i), 1) for i in range(len(self.args.arm_end_pose_names))]
        self.robot_base_vel_subscriber = [self.create_subscription(Odometry, self.args.robot_base_vel_topics[i], partial(self.robot_base_vel_callback, i), 1) for i in range(len(self.args.robot_base_vel_names))]

        self.camera_color_config_subscriber = [self.create_subscription(CameraInfo, self.args.camera_color_config_topics[i], partial(self.camera_color_config_callback, i), qos_profile_sensor_data) for i in range(len(self.args.camera_color_names))]
        self.camera_depth_config_subscriber = [self.create_subscription(CameraInfo, self.args.camera_depth_config_topics[i], partial(self.camera_depth_config_callback, i), qos_profile_sensor_data) for i in range(len(self.args.camera_depth_names))]
        self.camera_point_cloud_config_subscriber = [self.create_subscription(CameraInfo, self.args.camera_point_cloud_config_topics[i], partial(self.camera_point_cloud_config_callback, i), qos_profile_sensor_data) for i in range(len(self.args.camera_point_cloud_names))]

        if self.args.dry_run:
            self.arm_joint_state_ctrl_publisher = []
            self.arm_end_pose_ctrl_publisher = []
            self.robot_base_vel_ctrl_publisher = None
        else:
            self.arm_joint_state_ctrl_publisher = [self.create_publisher(JointState, self.args.arm_joint_state_ctrl_topics[i], 10) for i in range(len(self.args.arm_joint_state_ctrl_topics))]
            self.arm_end_pose_ctrl_publisher = [self.create_publisher(PoseStamped, self.args.arm_end_pose_ctrl_topics[i], 10) for i in range(len(self.args.arm_end_pose_ctrl_topics))]
            self.robot_base_vel_ctrl_publisher = self.create_publisher(Twist, self.args.robot_base_vel_ctrl_topic, 10)

        # self.inference_status_service = self.create_service(StatusSrv, self.args.aloha_inference_status_service, self.change_inference_status)
        self.inference_status = -1

        self.arm_joint_state_ctrl_thread = None
        self.arm_joint_state_ctrl_thread_return_lock = threading.Lock()
        self.arm_joint_state_ctrl_thread_return_lock.acquire()

        self.last_ctrl_arm_joint_state = None

        self.k = 3
        self.times = np.array([i for i in range(self.k)])
        self.arm_joint_state_ctrl_history_list = []

        self.arm_end_pose_ctrl_thread = None
        self.arm_end_pose_ctrl_thread_return_lock = threading.Lock()
        self.arm_end_pose_ctrl_thread_return_lock.acquire()

        self.last_ctrl_arm_end_poses = []
        self.arm_end_pose_ctrl_history_list = []

        self.model_inference_thread = threading.Thread(target=self.model_inference)
        self.model_inference_thread.start()

    def _compute_ensemble_action(self, chunk_history, t, blend_total, ensemble_k):
        """Compute ACT-style exponentially weighted action across overlapping chunks with cosine ramp-in."""
        valid = [c for c in chunk_history if 0 <= (t - c["t_start"]) < c["actions"].shape[1]]
        if not valid:
            return None, 0
        if len(valid) == 1:
            c0 = valid[0]
            return c0["actions"][0, t - c0["t_start"]].copy(), 1

        def _weighted_avg(chunks):
            if ensemble_k < 0 or len(chunks) == 1:
                last = chunks[-1]
                return last["actions"][0, t - last["t_start"]].copy()
            ages = np.array([max(0, t - c["t_start"]) for c in chunks], dtype=np.float64)
            weights = np.exp(-ensemble_k * (ages - ages.min()))
            weights /= weights.sum()
            acc = np.zeros_like(chunks[-1]["actions"][0, t - chunks[-1]["t_start"]], dtype=np.float64)
            for w, c in zip(weights, chunks):
                acc += w * c["actions"][0, t - c["t_start"]]
            return acc.astype(chunks[-1]["actions"].dtype, copy=False)

        full_action = _weighted_avg(valid)
        older_action = _weighted_avg(valid[:-1])
        newest = valid[-1]
        steps_active = t - newest["applied_t"]
        if blend_total > 0 and 0 <= steps_active < blend_total:
            alpha = 0.5 * (1.0 - math.cos(math.pi * (steps_active + 1) / float(blend_total + 1)))
            return ((1.0 - alpha) * older_action + alpha * full_action).astype(full_action.dtype, copy=False), len(valid)
        return full_action, len(valid)

    def _compute_chunk_jump(self, prev_action_vec, new_action_vec):
        """Return max absolute arm-joint difference (rad) and joint label between two action vectors."""
        arm_dim = self.args.arm_joint_state_dim
        arm_names = self.args.arm_joint_state_names
        dim_total = arm_dim * len(arm_names)
        if dim_total == 0 or min(len(prev_action_vec), len(new_action_vec)) < dim_total:
            return 0.0, "n/a"
        arm_indices = [idx for idx in range(dim_total) if (idx % arm_dim) != (arm_dim - 1)]
        if not arm_indices:
            return 0.0, "n/a"
        diffs = np.abs(
            np.asarray(new_action_vec, dtype=np.float64)[arm_indices]
            - np.asarray(prev_action_vec, dtype=np.float64)[arm_indices]
        )
        worst_pos = int(np.argmax(diffs))
        worst_idx = arm_indices[worst_pos]
        return float(diffs[worst_pos]), f"{arm_names[worst_idx // arm_dim]}.J{(worst_idx % arm_dim) + 1}"

    def _record_chunk(self, chunk_history, new_actions, new_t_start, t, blend_total, ensemble_k, max_chunks):
        """Compute jump diagnostics, prune expired chunks, and append the newly arrived chunk."""
        prev_ref, _ = self._compute_ensemble_action(chunk_history, t, blend_total, ensemble_k)
        if prev_ref is not None and 0 <= (t - new_t_start) < new_actions.shape[1]:
            max_jump, jump_joint = self._compute_chunk_jump(prev_ref, new_actions[0, t - new_t_start])
        else:
            max_jump, jump_joint = 0.0, "n/a"
        updated = [c for c in chunk_history if 0 <= (t - c["t_start"]) < c["actions"].shape[1]]
        updated.append({
            "actions": new_actions,
            "t_start": new_t_start,
            "applied_t": t,
        })
        keep_n = 2 if ensemble_k < 0 else max_chunks
        return updated[-keep_n:], max_jump, jump_joint

    def model_inference(self):
        global inference_lock
        global inference_actions
        global inference_timestep
        global inference_state
        global inference_error
        global inference_duration
        global inference_rpc_duration
        global inference_rtc_guided
        global inference_rtc_delay
        global inference_rtc_exec_horizon
        global inference_thread
        global pre_instruction_attention_vector
        # instruction = np.load(self.args.lang_embeddings_path, allow_pickle=True).item()
        # instructions_vectors = instruction[f'full_instruction/vector']
        # instruction_index = random.randint(0, len(instructions_vectors) - 1)
        # pre_instruction_attention_vector = instructions_vectors[instruction_index]
        # pre_instruction_attention_vector = pre_instruction_attention_vector[np.newaxis, :]

        # 创建模型并加载语言嵌入
        policy = make_policy(self.args)

        joint_state0 = [[0, 0, 0, 0, 0, 0, 0.08] for _ in range(len(self.args.arm_joint_state_ctrl_topics))]
        joint_state0 = [[0.08895943197412852,-0.0027227136331104667,-0.002164208272472422,0.05822418384651613,0.3717376773821784,0.013508848410432699,0.0001] for _ in range(len(self.args.arm_joint_state_ctrl_topics))]
        # joint_state0 = [[0, 0.45, -0.75, 0.08, 1, 0, 0.08] for _ in range(len(self.args.arm_joint_state_ctrl_topics))]
        joint_state1 = [[0, 0, 0, 0, 0, 0, 0.0] for _ in range(len(self.args.arm_joint_state_ctrl_topics))]
        end_pose0 = [[0.05, 0, 0.2, 0, 0, 0, 1.6] for _ in range(len(self.args.arm_end_pose_ctrl_topics))]
        end_pose1 = [[0.05, 0, 0.2, 0, 0, 0, 0.0] for _ in range(len(self.args.arm_end_pose_ctrl_topics))]
        robot_base_vel0 = [0, 0, 0]
        robot_base_vel1 = [0, 0, 0]
        if not self.args.dry_run and not self.args.skip_init_pose:
            if self.args.use_arm_joint_state > 1:
                # self.arm_joint_state_ctrl(joint_state0)
                self.arm_joint_state_ctrl_linear_interpolation_thread(joint_state0, True, calc_step=True)
            if self.args.use_arm_end_pose > 1:
                self.arm_end_pose_ctrl(end_pose0)
                self.arm_joint_state_ctrl_linear_interpolation_thread(joint_state0, True, calc_step=True)
                # self.arm_end_pose_ctrl_linear_interpolation_thread(end_pose0, True, calc_step=True)
            if self.args.use_robot_base > 1:
                self.robot_base_vel_ctrl(robot_base_vel0)
        elif self.args.dry_run:
            print("[DRY-RUN] Skipping startup pose move; NO control commands will be published.")
        pre_inference_status = -1
        all_actions = None

        infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
        with infer_ctx:
            while rclpy.ok():
                t = 0
                max_t = 0
                all_actions = None
                t_start = 0
                cur_state = None
                chunk_applied_t = 0
                chunk_history = []
                blend_total = max(0, int(self.args.chunk_blend_steps))
                max_chunks = max(1, int(self.args.temporal_ensemble_max_chunks))
                ensemble_k = float(self.args.temporal_ensemble_k)
                if self.args.use_rtc_guidance:
                    if not getattr(self.args, "chunk_blend_steps_explicit", False):
                        blend_total = 0
                    if not getattr(self.args, "temporal_ensemble_k_explicit", False):
                        ensemble_k = -1.0
                    print(
                        f"[RTC] Active mode: pos_lookahead_step={self.args.pos_lookahead_step}, "
                        f"ensemble_k={ensemble_k}, blend={blend_total}, "
                        f"max_joint_delta={self.args.max_joint_delta}",
                        flush=True,
                    )
                ema_infer_s = 0.12
                chunk_count = 0
                ctrl_freq = max(float(self.args.ctrl_freq), 1.0)
                if inference_thread is not None:
                    inference_thread.join()
                    inference_thread = None
                while t < self.args.max_publish_step and rclpy.ok():
                    inference_status = self.get_inference_status()
                    if inference_status == -1:
                        if self.args.dry_run:
                            self.set_inference_status(0)
                        else:
                            input("Please press any key to start inference:")
                            self.set_inference_status(0)
                    is_new_action = False
                    if self.args.prefetch_steps >= 0:
                        lead_steps = self.args.prefetch_steps
                    else:
                        lead_steps = math.ceil(ema_infer_s * ctrl_freq) + 1
                    lead_steps = max(0, min(lead_steps, max(0, self.args.chunk_size - 2)))
                    if self.args.asynchronous_inference:
                        if all_actions is None or t >= max_t or self.args.pos_lookahead_step == 0:
                            need_trigger = True
                        else:
                            target_switch_t = min(chunk_applied_t + self.args.pos_lookahead_step, max_t)
                            trigger_t = max(chunk_applied_t, target_switch_t - lead_steps)
                            need_trigger = (t >= trigger_t)
                        if inference_thread is None and need_trigger and self.check_frame():
                            if all_actions is not None and self.args.use_rtc_guidance:
                                rtc_prev_chunk = all_actions[0].copy()
                                rtc_executed_steps = max(0, int(t - t_start))
                                rtc_delay = (
                                    self.args.rtc_inference_delay
                                    if self.args.rtc_inference_delay > 0
                                    else max(1, math.ceil(ema_infer_s * ctrl_freq))
                                )
                                rtc_exec_horizon = (
                                    self.args.rtc_execute_horizon
                                    if self.args.rtc_execute_horizon > 0
                                    else self.args.pos_lookahead_step
                                )
                            else:
                                rtc_prev_chunk = None
                                rtc_executed_steps = 0
                                rtc_delay = None
                                rtc_exec_horizon = None
                            inference_thread = threading.Thread(
                                target=inference_process,
                                args=(
                                    self.args,
                                    t,
                                    self,
                                    policy,
                                    rtc_prev_chunk,
                                    rtc_executed_steps,
                                    rtc_delay,
                                    rtc_exec_horizon,
                                ),
                            )
                            inference_thread.start()

                        if inference_thread is not None and (not inference_thread.is_alive() or t >= max_t):
                            wait_t0 = time.perf_counter()
                            was_alive = inference_thread.is_alive()
                            inference_thread.join()
                            wait_ms = (time.perf_counter() - wait_t0) * 1000.0 if was_alive else 0.0
                            with inference_lock:
                                inference_thread = None
                                err = inference_error
                                new_actions = inference_actions
                                new_t_start = inference_timestep
                                new_state = inference_state
                                infer_dur_s = inference_duration
                                rpc_dur_s = inference_rpc_duration
                                used_rtc = inference_rtc_guided
                                used_rtc_delay = inference_rtc_delay
                                used_rtc_exec = inference_rtc_exec_horizon
                            if err is not None or new_actions is None or new_t_start is None:
                                print(f"[ERROR] Inference failed ({err}); shutting down cleanly without publishing control commands.", flush=True)
                                if rclpy.ok():
                                    rclpy.shutdown()
                                return
                            eff_chunk_size = min(self.args.chunk_size, new_actions.shape[1])
                            if t - new_t_start >= eff_chunk_size:
                                print(
                                    f"[WARN] Stale chunk discarded (t={t}, t_start={new_t_start}, eff_chunk_size={eff_chunk_size})",
                                    flush=True,
                                )
                                if all_actions is None or t >= max_t:
                                    continue
                            else:
                                chunk_history, max_jump, jump_joint = self._record_chunk(
                                    chunk_history, new_actions, new_t_start, t, blend_total, ensemble_k, max_chunks
                                )
                                all_actions = new_actions
                                t_start = new_t_start
                                cur_state = new_state
                                chunk_applied_t = t
                                max_t = t_start + eff_chunk_size
                                is_new_action = True
                                chunk_count += 1
                                if self.args.use_rtc_guidance:
                                    rtc_guidance_stats['total_chunks'] += 1
                                    if used_rtc:
                                        rtc_guidance_stats['guided_chunks'] += 1
                                if chunk_count >= 1 and infer_dur_s is not None and 0.01 <= infer_dur_s <= 2.0:
                                    if chunk_count == 1:
                                        ema_infer_s = infer_dur_s
                                    else:
                                        ema_infer_s = 0.7 * ema_infer_s + 0.3 * infer_dur_s
                                infer_ms = infer_dur_s * 1000.0 if infer_dur_s is not None else -1.0
                                rpc_ms = rpc_dur_s * 1000.0 if rpc_dur_s is not None else -1.0
                                rtc_log = ""
                                if self.args.use_rtc_guidance:
                                    rtc_log = f" rtc_d={used_rtc_delay} rtc_exec={used_rtc_exec}"
                                print(
                                    f"[ASYNC] chunk#{chunk_count} t={t} t_start={t_start} offset={t - t_start} "
                                    f"infer={infer_ms:.1f}ms rpc={rpc_ms:.1f}ms wait={wait_ms:.1f}ms lead={lead_steps} "
                                    f"max_jump={max_jump:.3f}rad({jump_joint}) ens={len(chunk_history)}{rtc_log}",
                                    flush=True,
                                )
                    else:
                        need_sync = (
                            all_actions is None
                            or t >= max_t
                            or self.args.pos_lookahead_step == 0
                            or t >= chunk_applied_t + self.args.pos_lookahead_step
                        )
                        if need_sync and self.check_frame():
                            if all_actions is not None and self.args.use_rtc_guidance:
                                rtc_prev_chunk = all_actions[0].copy()
                                rtc_executed_steps = max(0, int(t - t_start))
                                rtc_delay = (
                                    self.args.rtc_inference_delay
                                    if self.args.rtc_inference_delay > 0
                                    else max(1, math.ceil(ema_infer_s * ctrl_freq))
                                )
                                rtc_exec_horizon = (
                                    self.args.rtc_execute_horizon
                                    if self.args.rtc_execute_horizon > 0
                                    else self.args.pos_lookahead_step
                                )
                            else:
                                rtc_prev_chunk = None
                                rtc_executed_steps = 0
                                rtc_delay = None
                                rtc_exec_horizon = None
                            inference_process(
                                self.args,
                                t,
                                self,
                                policy,
                                rtc_prev_chunk,
                                rtc_executed_steps,
                                rtc_delay,
                                rtc_exec_horizon,
                            )
                            with inference_lock:
                                err = inference_error
                                new_actions = inference_actions
                                new_t_start = inference_timestep
                                new_state = inference_state
                                used_rtc = inference_rtc_guided
                            if err is not None or new_actions is None or new_t_start is None:
                                print(f"[ERROR] Inference failed ({err}); shutting down cleanly without publishing control commands.", flush=True)
                                if rclpy.ok():
                                    rclpy.shutdown()
                                return
                            eff_chunk_size = min(self.args.chunk_size, new_actions.shape[1])
                            chunk_history, _, _ = self._record_chunk(
                                chunk_history, new_actions, new_t_start, t, blend_total, ensemble_k, max_chunks
                            )
                            all_actions = new_actions
                            t_start = new_t_start
                            cur_state = new_state
                            chunk_applied_t = t
                            max_t = t_start + eff_chunk_size
                            is_new_action = True
                            chunk_count += 1
                            if self.args.use_rtc_guidance:
                                rtc_guidance_stats['total_chunks'] += 1
                                if used_rtc:
                                    rtc_guidance_stats['guided_chunks'] += 1
                    if all_actions is None or t >= max_t:
                        if self.args.dry_run:
                            time.sleep(0.05)
                            continue
                        print("inference time error")
                        time.sleep(0.01)
                        continue
                    if self.args.dry_run and is_new_action:
                        dim_total = self.args.arm_joint_state_dim * len(self.args.arm_joint_state_names)
                        chunk14 = all_actions[0, :, :dim_total]
                        act0 = chunk14[0]
                        delta0 = act0 - cur_state if cur_state is not None else act0 * 0.0
                        g_vals = np.concatenate([chunk14[:, 6], chunk14[:, 13]]) if dim_total >= 14 else np.array([])
                        would_clip = bool(
                            g_vals.size > 0
                            and (
                                (g_vals < self.args.gripper_clip_min).any()
                                or (self.args.gripper_clip_max > 0 and (g_vals > self.args.gripper_clip_max).any())
                            )
                        )
                        print(f"[DRY-RUN t={t}] chunk_shape={all_actions.shape}, finite={bool(np.isfinite(all_actions).all())}")
                        if cur_state is not None:
                            print(f"  state      : {np.round(cur_state, 4)}")
                        print(f"  action[0]  : {np.round(act0, 4)}")
                        print(f"  delta[0]   : {np.round(delta0, 4)}")
                        print(f"  chunk_min  : {np.round(chunk14.min(axis=0), 4)}")
                        print(f"  chunk_max  : {np.round(chunk14.max(axis=0), 4)}")
                        print(f"  grip_clip  : min={self.args.gripper_clip_min}, max={self.args.gripper_clip_max}, would_clip={would_clip}")
                    raw_action, _ = self._compute_ensemble_action(chunk_history, t, blend_total, ensemble_k)
                    if raw_action is None:
                        raw_action = all_actions[0, t - t_start].copy()
                    if self.args.dry_run:
                        print("t:", t)
                        t += 1
                        time.sleep(1.0 / ctrl_freq)
                        continue
                    if self.args.use_arm_joint_state > 1:
                        action_joint_state = raw_action[:self.args.arm_joint_state_dim * len(self.args.arm_joint_state_names)]
                        raw_action = raw_action[self.args.arm_joint_state_dim * len(self.args.arm_joint_state_names):]
                        action_joint_state = [action_joint_state[i*self.args.arm_joint_state_dim:(i+1)*self.args.arm_joint_state_dim] for i in range(len(self.args.arm_joint_state_names))]
                        self.arm_joint_state_ctrl_interpolation_thread(action_joint_state, self.args.blocking_publish, is_new_action if self.args.asynchronous_inference else False)
                        # self.arm_joint_state_ctrl(action_joint_state)
                        # ctrl_rate.sleep()
                    if self.args.use_arm_end_pose > 1:
                        action_end_pose = raw_action[:self.args.arm_end_pose_dim * len(self.args.arm_end_pose_names)]
                        raw_action = raw_action[self.args.arm_end_pose_dim * len(self.args.arm_end_pose_names):]
                        action_end_pose = [action_end_pose[i*self.args.arm_end_pose_dim:(i+1)*self.args.arm_end_pose_dim] for i in range(len(self.args.arm_end_pose_names))]
                        self.arm_end_pose_ctrl_linear_interpolation_thread(action_end_pose, self.args.blocking_publish, calc_step=False)
                        # self.arm_end_pose_ctrl(action_end_pose)
                        # ctrl_rate.sleep()
                    if self.args.use_robot_base > 1:
                        action_robot_base = raw_action[:self.args.robot_base_dim]
                        self.robot_base_vel_ctrl(action_robot_base)
                    print("t:", t)
                    t += 1
                if self.args.dry_run:
                    if self.args.use_rtc_guidance:
                        print_rtc_guidance_summary()
                    print(f"[DRY-RUN] Reached max_publish_step={self.args.max_publish_step}, shutting down cleanly.")
                    if rclpy.ok():
                        rclpy.shutdown()
                    break

    def get_camera_color_intrinsic(self, index):
        return self.camera_color_intrinsics[index]

    def get_camera_depth_intrinsic(self, index):
        return self.camera_depth_intrinsics[index]

    def get_camera_point_cloud_intrinsic(self, index):
        return self.camera_point_cloud_intrinsics[index]

    def get_camera_color_extrinsic(self, index):
        return self.camera_color_extrinsics[index]

    def get_camera_depth_extrinsic(self, index):
        return self.camera_depth_extrinsics[index]

    def get_camera_point_cloud_extrinsic(self, index):
        return self.camera_point_cloud_extrinsics[index]

    def instruction_callback(self, msg):
        self.instruction = msg.data

    def camera_color_callback(self, index, msg):
        if self.camera_color_deques[index].size() >= 200:
            self.camera_color_deques[index].popleft()
        self.camera_color_deques[index].append(msg)

    def camera_depth_callback(self, index, msg):
        if self.camera_depth_deques[index].size() >= 200:
            self.camera_depth_deques[index].popleft()
        self.camera_depth_deques[index].append(msg)

    def camera_point_cloud_callback(self, index, msg):
        if self.camera_point_cloud_deques[index].size() >= 200:
            self.camera_point_cloud_deques[index].popleft()
        self.camera_point_cloud_deques[index].append(msg)

    def arm_joint_state_callback(self, index, msg):
        if self.arm_joint_state_deques[index].size() >= 200:
            self.arm_joint_state_deques[index].popleft()
        self.arm_joint_state_deques[index].append(msg)

    def arm_end_pose_callback(self, index, msg):
        if self.arm_end_pose_deques[index].size() >= 200:
            self.arm_end_pose_deques[index].popleft()
        self.arm_end_pose_deques[index].append(msg)

    def robot_base_vel_callback(self, index, msg):
        if self.robot_base_vel_deques[index].size() >= 200:
            self.robot_base_vel_deques[index].popleft()
        self.robot_base_vel_deques[index].append(msg)

    def camera_color_config_callback(self, index, msg):
        self.camera_color_intrinsics[index] = np.array(msg.k).reshape(3, 3)
        if self.camera_color_extrinsics[index] is not None and not np.array_equal(self.camera_color_extrinsics[index], np.eye(4)):
            return
        # 使用一次性定时器延迟执行TF查找
        def lookup_tf():
            try:
                # print(f"Looking up transform: {self.args.camera_color_parent_frame_ids[index]} -> {msg.header.frame_id}")
                # 检查变换是否可用（不使用阻塞的timeout）
                if self.tf_buffer.can_transform(
                    self.args.camera_color_parent_frame_ids[index], 
                    msg.header.frame_id, 
                    rclpy.time.Time()
                ):
                    transform = self.tf_buffer.lookup_transform(
                        self.args.camera_color_parent_frame_ids[index], 
                        msg.header.frame_id, 
                        rclpy.time.Time()
                    )
                    
                    trans = transform.transform.translation
                    rot = transform.transform.rotation
                    rot = euler_from_quaternion([rot.x, rot.y, rot.z, rot.w])
                    self.camera_color_extrinsics[index] = create_transformation_matrix(trans.x, trans.y, trans.z, rot[0], rot[1], rot[2])
                    # print(f"Successfully got camera_color transform {index}")
                    # 取消定时器并销毁订阅
                    # timer.cancel()
                    self.destroy_subscription(self.camera_color_config_subscriber[index])
                else:
                    # print(f"Transform not available for camera_color {index}, using identity")
                    self.camera_color_extrinsics[index] = np.eye(4)
                    
            except Exception as e:
                # print(f'Failed to get camera_color transform {index}: {e}, using identity')
                self.camera_color_extrinsics[index] = np.eye(4)
        
        # 创建一次性定时器
        lookup_tf()
        # timer = self.create_timer(2.0, lookup_tf)

    def camera_depth_config_callback(self, index, msg):
        self.camera_depth_intrinsics[index] = np.array(msg.k).reshape(3, 3)
        if self.camera_depth_extrinsics[index] is not None and not np.array_equal(self.camera_depth_extrinsics[index], np.eye(4)):
            return
        # 使用一次性定时器延迟执行TF查找
        def lookup_tf():
            try:
                # print(f"Looking up transform: {self.args.camera_depth_parent_frame_ids[index]} -> {msg.header.frame_id}")
                
                # 检查变换是否可用（不使用阻塞的timeout）
                if self.tf_buffer.can_transform(
                    self.args.camera_depth_parent_frame_ids[index], 
                    msg.header.frame_id, 
                    rclpy.time.Time()
                ):
                    transform = self.tf_buffer.lookup_transform(
                        self.args.camera_depth_parent_frame_ids[index], 
                        msg.header.frame_id, 
                        rclpy.time.Time()
                    )
                    
                    trans = transform.transform.translation
                    rot = transform.transform.rotation
                    rot = euler_from_quaternion([rot.x, rot.y, rot.z, rot.w])
                    self.camera_depth_extrinsics[index] = create_transformation_matrix(trans.x, trans.y, trans.z, rot[0], rot[1], rot[2])
                    # print(f"Successfully got camera_depth transform {index}")
                    # 取消定时器并销毁订阅
                    # timer.cancel()
                    self.destroy_subscription(self.camera_depth_config_subscriber[index])
                else:
                    # print(f"Transform not available for camera_depth {index}, using identity")
                    self.camera_depth_extrinsics[index] = np.eye(4)
                    
            except Exception as e:
                # print(f'Failed to get camera_depth transform {index}: {e}, using identity')
                self.camera_depth_extrinsics[index] = np.eye(4)
        
        # 创建一次性定时器
        lookup_tf()
        # timer = self.create_timer(2.0, lookup_tf)

    def camera_point_cloud_config_callback(self, index, msg):
        self.camera_point_cloud_intrinsics[index] = np.array(msg.k).reshape(3, 3)
        if self.camera_point_cloud_extrinsics[index] is not None and not np.array_equal(self.camera_point_cloud_extrinsics[index], np.eye(4)):
            return
        
        # 使用一次性定时器延迟执行TF查找
        def lookup_tf():
            try:
                # print(f"Looking up transform: {self.args.camera_point_cloud_parent_frame_ids[index]} -> {msg.header.frame_id}")
                
                # 检查变换是否可用（不使用阻塞的timeout）
                if self.tf_buffer.can_transform(
                    self.args.camera_point_cloud_parent_frame_ids[index], 
                    msg.header.frame_id, 
                    rclpy.time.Time()
                ):
                    transform = self.tf_buffer.lookup_transform(
                        self.args.camera_point_cloud_parent_frame_ids[index], 
                        msg.header.frame_id, 
                        rclpy.time.Time()
                    )
                    
                    trans = transform.transform.translation
                    rot = transform.transform.rotation
                    rot = euler_from_quaternion([rot.x, rot.y, rot.z, rot.w])
                    self.camera_point_cloud_extrinsics[index] = create_transformation_matrix(trans.x, trans.y, trans.z, rot[0], rot[1], rot[2])
                    # print(f"Successfully got camera_point_cloud transform {index}")
                    # 取消定时器并销毁订阅
                    # timer.cancel()
                    self.destroy_subscription(self.camera_point_cloud_config_subscriber[index])
                else:
                    # print(f"Transform not available for camera_point_cloud {index}, using identity")
                    self.camera_point_cloud_extrinsics[index] = np.eye(4)
                    
            except Exception as e:
                # print(f'Failed to get camera_point_cloud transform {index}: {e}, using identity')
                self.camera_point_cloud_extrinsics[index] = np.eye(4)
        
        # 创建一次性定时器
        lookup_tf()
        # timer = self.create_timer(2.0, lookup_tf)

    def interpolation_param(self, positions):
        positions = np.array(positions)
        # 构建矩阵A和向量b
        A = [np.ones_like(self.times)]
        for i in range(self.k - 1):
            A.append(self.times ** (i + 1))
        A = np.vstack(A).T
        b = positions
        # 解线性方程组得到多项式系数
        coeffs = np.linalg.solve(A, b)
        # 使用多项式系数计算给定时间的速度
        return coeffs

    def arm_joint_state_ctrl(self, joint_states):
        if self.args.dry_run:
            return
        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.header.stamp = self.get_clock().now().to_msg()
        joint_state_msg.name = [f'joint{i+1}' for i in range(self.args.arm_joint_state_dim)]
        self.last_ctrl_arm_joint_state = joint_states
        for i in range(len(joint_states)):
            joint_state_msg.position = [float(v) for v in joint_states[i]]
            joint_state_msg.position[6] += self.args.gripper_offset[i]
            joint_state_msg.position[6] = max(self.args.gripper_clip_min, joint_state_msg.position[6])
            if self.args.gripper_clip_max > 0:
                joint_state_msg.position[6] = min(self.args.gripper_clip_max, joint_state_msg.position[6])
            self.arm_joint_state_ctrl_publisher[i].publish(joint_state_msg)

    def _sleep_until(self, target_perf_time):
        remaining = target_perf_time - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    def arm_joint_state_ctrl_interpolation(self, joint_states, is_new_action):
        is_first_step = (self.last_ctrl_arm_joint_state is None)
        if is_first_step:
            last_ctrl_joint_state = np.concatenate(
                [np.array(self.arm_joint_state_deques[i].right().position) for i in range(len(self.args.arm_joint_state_names))], axis=0)
        else:
            last_ctrl_joint_state = np.concatenate(
                [np.array(joint_state) for joint_state in self.last_ctrl_arm_joint_state], axis=0)

        ctrl_joint_state = np.concatenate(
                [np.array(joint_state) for joint_state in joint_states], axis=0)
        joint_state_diff = ctrl_joint_state - last_ctrl_joint_state
        max_abs_diff = float(np.max(np.abs(joint_state_diff)))
        arm_dim = self.args.arm_joint_state_dim
        arm_diffs = [
            np.max(np.abs(joint_state_diff[i * arm_dim : (i + 1) * arm_dim - 1]))
            for i in range(len(self.args.arm_joint_state_names))
            if arm_dim > 1
        ]
        max_arm_abs_diff = float(max(arm_diffs)) if arm_diffs else max_abs_diff

        ctrl_freq = max(float(self.args.ctrl_freq), 1.0)
        step_duration = 1.0 / ctrl_freq
        normal_sub_steps = max(1, int(round(200.0 / ctrl_freq)))

        if max_arm_abs_diff > 0.5:
            step = max(1, int(max([max(abs(joint_state_diff[i*self.args.arm_joint_state_dim: (i+1)*self.args.arm_joint_state_dim-1]) / np.array(self.args.arm_steps_length[:self.args.arm_joint_state_dim-1])) for i in range(len(self.args.arm_joint_state_names))])))
        elif is_new_action and self.args.new_action_smooth_step > 0:
            step = int(self.args.new_action_smooth_step)
        elif is_first_step and max_arm_abs_diff > 0.05:
            step = min(50, max(normal_sub_steps, int(max_arm_abs_diff / 0.005)))
        elif self.args.max_joint_delta > 0 and max_arm_abs_diff > self.args.max_joint_delta:
            max_rad_per_sec = self.args.max_joint_delta * ctrl_freq
            needed_duration = max_arm_abs_diff / max_rad_per_sec
            step = max(normal_sub_steps + 1, int(math.ceil(needed_duration * 200.0)))
            print(
                f"[CLAMP] arm_diff={max_arm_abs_diff:.3f}rad > max_joint_delta={self.args.max_joint_delta:.3f}rad "
                f"-> smooth {step} steps ({step * 5}ms)",
                flush=True,
            )
        else:
            step = 0

        if step > 0:
            sub_dt = 1.0 / 200.0
            next_t = time.perf_counter()
            joint_state_list = np.linspace(last_ctrl_joint_state, ctrl_joint_state, step + 1)
            for i in range(1, len(joint_state_list)):
                if not rclpy.ok() or self.arm_joint_state_ctrl_thread_return_lock.acquire(False):
                    return
                ctrl_joint_state_step = [joint_state_list[i][j*self.args.arm_joint_state_dim: (j+1)*self.args.arm_joint_state_dim] for j in range(len(self.args.arm_joint_state_names))]
                self.arm_joint_state_ctrl(ctrl_joint_state_step)
                next_t += sub_dt
                self._sleep_until(next_t)
            self.arm_joint_state_ctrl_history_list = [
                [joint_state_list[max(0, step - (self.k - 1 - m) * normal_sub_steps)][j*self.args.arm_joint_state_dim: (j+1)*self.args.arm_joint_state_dim]
                 for j in range(len(self.args.arm_joint_state_names))]
                for m in range(self.k)
            ]
            return

        if len(self.arm_joint_state_ctrl_history_list) == 0:
            for i in range(self.k):
                self.arm_joint_state_ctrl_history_list.append([last_ctrl_joint_state[j*self.args.arm_joint_state_dim: (j+1)*self.args.arm_joint_state_dim] for j in range(len(self.args.arm_joint_state_names))])
        self.arm_joint_state_ctrl_history_list.append(joint_states)
        self.arm_joint_state_ctrl_history_list = self.arm_joint_state_ctrl_history_list[-self.k:]
        coeffs = [self.interpolation_param([self.arm_joint_state_ctrl_history_list[k][i][j] for k in range(self.k)]) for i in range(len(self.args.arm_joint_state_names)) for j in range(self.args.arm_joint_state_dim)]
        sub_steps = normal_sub_steps
        sub_dt = step_duration / sub_steps
        next_t = time.perf_counter()
        for i in range(sub_steps):
            if not rclpy.ok() or self.arm_joint_state_ctrl_thread_return_lock.acquire(False):
                return
            ctrl_joint_state = [np.polyval(coeffs[j][::-1], (self.k - 2) + (i + 1) * (1.0 / sub_steps)) for j in range(len(coeffs))]
            self.arm_joint_state_ctrl([ctrl_joint_state[j*self.args.arm_joint_state_dim: (j+1)*self.args.arm_joint_state_dim] for j in range(len(self.args.arm_joint_state_names))])
            next_t += sub_dt
            self._sleep_until(next_t)

    def arm_joint_state_ctrl_linear_interpolation(self, joint_states, calc_step):
        if self.last_ctrl_arm_joint_state is None:
            last_ctrl_joint_state = np.concatenate(
                [np.array(self.arm_joint_state_deques[i].right().position) for i in range(len(self.args.arm_joint_state_names))], axis=0)
        else:
            last_ctrl_joint_state = np.concatenate(
                [np.array(joint_state) for joint_state in self.last_ctrl_arm_joint_state], axis=0)

        ctrl_joint_state = np.concatenate(
                [np.array(joint_state) for joint_state in joint_states], axis=0)
        joint_state_diff = ctrl_joint_state - last_ctrl_joint_state

        hz = 200
        if calc_step:
            step = int(max([max(abs(joint_state_diff[i*self.args.arm_joint_state_dim: (i+1)*self.args.arm_joint_state_dim-1]) / np.array(self.args.arm_steps_length[:self.args.arm_joint_state_dim-1])) for i in range(len(self.args.arm_joint_state_names))]))
            step = 1 if step == 0 else step
        else:
            step = 10
        sub_dt = 1.0 / hz
        next_t = time.perf_counter()
        append_to_history_list_step = 10
        joint_state_list = np.linspace(last_ctrl_joint_state, ctrl_joint_state, step + 1)
        for i in range(1, len(joint_state_list)):
            if not rclpy.ok() or self.arm_joint_state_ctrl_thread_return_lock.acquire(False):
                return
            ctrl_joint_state = [joint_state_list[i][j * self.args.arm_joint_state_dim: (j + 1) * self.args.arm_joint_state_dim] for j in range(len(self.args.arm_joint_state_names))]
            self.arm_joint_state_ctrl(ctrl_joint_state)
            if i % append_to_history_list_step == 0 or i + 1 == len(joint_state_list):
                self.arm_joint_state_ctrl_history_list.append(ctrl_joint_state)
            next_t += sub_dt
            self._sleep_until(next_t)
        self.arm_joint_state_ctrl_history_list = self.arm_joint_state_ctrl_history_list[-self.k:]
        return

    def arm_joint_state_ctrl_interpolation_thread(self, joint_states, block, is_new_action):
        if self.arm_joint_state_ctrl_thread is not None:
            if self.args.preemptive_publishing and self.arm_joint_state_ctrl_thread_return_lock.locked():
                self.arm_joint_state_ctrl_thread_return_lock.release()
            self.arm_joint_state_ctrl_thread.join()
            self.arm_joint_state_ctrl_thread_return_lock.acquire(False)
            self.arm_joint_state_ctrl_thread = None
        self.arm_joint_state_ctrl_thread = threading.Thread(target=self.arm_joint_state_ctrl_interpolation,
                                                            args=(joint_states, is_new_action))
        self.arm_joint_state_ctrl_thread.start()
        if block:
            self.arm_joint_state_ctrl_thread.join()

    def arm_joint_state_ctrl_linear_interpolation_thread(self, joint_states, block, calc_step):
        if self.arm_joint_state_ctrl_thread is not None:
            if self.args.preemptive_publishing and self.arm_joint_state_ctrl_thread_return_lock.locked():
                self.arm_joint_state_ctrl_thread_return_lock.release()
            self.arm_joint_state_ctrl_thread.join()
            self.arm_joint_state_ctrl_thread_return_lock.acquire(False)
            self.arm_joint_state_ctrl_thread = None
        self.arm_joint_state_ctrl_thread = threading.Thread(target=self.arm_joint_state_ctrl_linear_interpolation,
                                                            args=(joint_states, calc_step))
        self.arm_joint_state_ctrl_thread.start()
        if block:
            self.arm_joint_state_ctrl_thread.join()

    def arm_end_pose_ctrl(self, end_poses):
        if self.args.dry_run:
            return
        # print("left:", left)
        # print("right:", right)
        end_pose_msg = PoseStamped()
        end_pose_msg.header = Header()
        end_pose_msg.header.frame_id = "map"
        end_pose_msg.header.stamp = self.get_clock().now().to_msg()
        self.last_ctrl_arm_end_poses.append(end_poses)
        self.last_ctrl_arm_end_poses = self.last_ctrl_arm_end_poses[-self.args.obs_history_num:]
        for i in range(len(end_poses)):
            end_pose_msg.pose.position.x = float(end_poses[i][0])
            end_pose_msg.pose.position.y = float(end_poses[i][1])
            end_pose_msg.pose.position.z = float(end_poses[i][2])
            # q = quaternion_from_euler(end_poses[i][3], end_poses[i][4], end_poses[i][5])
            # end_pose_msg.pose.orientation.x = q[0]
            # end_pose_msg.pose.orientation.y = q[1]
            # end_pose_msg.pose.orientation.z = q[2]
            # end_pose_msg.pose.orientation.w = q[3]
            end_pose_msg.pose.orientation.x = float(end_poses[i][3])
            end_pose_msg.pose.orientation.y = float(end_poses[i][4])
            end_pose_msg.pose.orientation.z = float(end_poses[i][5])
            end_pose_msg.pose.orientation.w = float(end_poses[i][6])
            end_pose_msg.pose.orientation.w += self.args.gripper_offset[i]
            self.arm_end_pose_ctrl_publisher[i].publish(end_pose_msg)

    def arm_end_pose_ctrl_linear_interpolation(self, end_poses, calc_step):
        if len(self.last_ctrl_arm_end_poses) == 0:
            last_ctrl_end_pose = np.concatenate([
                np.array([self.arm_end_pose_deques[i].right().pose.position.x, self.arm_end_pose_deques[i].right().pose.position.y,
                          self.arm_end_pose_deques[i].right().pose.position.z,
                          self.arm_end_pose_deques[i].right().pose.orientation.x, self.arm_end_pose_deques[i].right().pose.orientation.y,
                          self.arm_end_pose_deques[i].right().pose.orientation.z, self.arm_end_pose_deques[i].right().pose.orientation.w])
                for i in range(len(self.args.arm_end_pose_names))], axis=0)
        else:
            last_ctrl_end_pose = np.concatenate(
                [np.array(end_poses) for end_poses in self.last_ctrl_arm_end_poses[-1]], axis=0)

        hz = 200
        if calc_step:
            ctrl_end_pose = np.concatenate([np.array(end_pose) for end_pose in end_poses], axis=0)
            end_pose_diff = ctrl_end_pose - last_ctrl_end_pose

            step_position = int(max([max(abs(end_pose_diff[i*self.args.arm_end_pose_dim: i*self.args.arm_end_pose_dim+3]) / np.array(self.args.arm_steps_length[:3])) for i in range(len(self.args.arm_end_pose_names))]))
            step_grasp = int(max([abs(end_pose_diff[(i+1)*self.args.arm_end_pose_dim-1]) / np.array(self.args.arm_steps_length[self.args.arm_end_pose_dim-1]) for i in range(len(self.args.arm_end_pose_names))]))
            step = max([step_grasp, step_position])
        else:
            step = 10
        sub_dt = 1.0 / hz
        next_t = time.perf_counter()

        ctrl_traj_xyzg = []
        ctrl_traj_xyzw = []
        for i in range(len(self.args.arm_end_pose_names)):
            ctrl_end_pose_xyzg = [end_poses[i][0], end_poses[i][1], end_poses[i][2], end_poses[i][6]]
            ctrl_end_pose_xyzw = quaternion_from_euler(end_poses[i][3], end_poses[i][4], end_poses[i][5])
            last_ctrl_end_pose_xyzg = [last_ctrl_end_pose[i*self.args.arm_end_pose_dim+0], last_ctrl_end_pose[i*self.args.arm_end_pose_dim+1], last_ctrl_end_pose[i*self.args.arm_end_pose_dim+2], last_ctrl_end_pose[i*self.args.arm_end_pose_dim+6]]
            last_ctrl_end_pose_xyzw = quaternion_from_euler(last_ctrl_end_pose[i*self.args.arm_end_pose_dim+3], last_ctrl_end_pose[i*self.args.arm_end_pose_dim+4], last_ctrl_end_pose[i*self.args.arm_end_pose_dim+5])
            traj_xyzg = np.linspace(last_ctrl_end_pose_xyzg, ctrl_end_pose_xyzg, step + 1)[1:]
            traj_xyzw = [geometric_slerp(np.array(last_ctrl_end_pose_xyzw), np.array(ctrl_end_pose_xyzw), (j+1) / step) for j in range(step)]
            ctrl_traj_xyzg.append(traj_xyzg)
            ctrl_traj_xyzw.append(traj_xyzw)
        for i in range(step):
            if not rclpy.ok() or self.arm_end_pose_ctrl_thread_return_lock.acquire(False):
                return
            ctrl_end_poses = []
            for j in range(len(self.args.arm_end_pose_names)):
                ctrl_rpy = euler_from_quaternion([ctrl_traj_xyzw[j][i][0], ctrl_traj_xyzw[j][i][1], ctrl_traj_xyzw[j][i][2], ctrl_traj_xyzw[j][i][3]])
                ctrl_end_pose = [ctrl_traj_xyzg[j][i][0], ctrl_traj_xyzg[j][i][1], ctrl_traj_xyzg[j][i][2],
                                 ctrl_rpy[0], ctrl_rpy[1], ctrl_rpy[2],
                                 ctrl_traj_xyzg[j][i][3]]
                ctrl_end_poses.append(ctrl_end_pose)
            self.arm_end_pose_ctrl(ctrl_end_poses)
            next_t += sub_dt
            self._sleep_until(next_t)

    def arm_end_pose_ctrl_linear_interpolation_thread(self, end_poses, block, calc_step):
        if self.arm_end_pose_ctrl_thread is not None:
            if self.args.preemptive_publishing and self.arm_end_pose_ctrl_thread_return_lock.locked():
                self.arm_end_pose_ctrl_thread_return_lock.release()
            self.arm_end_pose_ctrl_thread.join()
            self.arm_end_pose_ctrl_thread_return_lock.acquire(False)
            self.arm_end_pose_ctrl_thread = None
        self.arm_end_pose_ctrl_thread = threading.Thread(target=self.arm_end_pose_ctrl_linear_interpolation,
                                                         args=(end_poses, calc_step))
        self.arm_end_pose_ctrl_thread.start()
        if block:
            self.arm_end_pose_ctrl_thread.join()

    def robot_base_vel_ctrl(self, vel):
        if self.args.dry_run or self.robot_base_vel_ctrl_publisher is None:
            return
        vel_msg = Twist()
        vel_msg.linear.x = vel[0]
        vel_msg.linear.y = vel[1]
        vel_msg.linear.z = 0
        vel_msg.angular.x = 0
        vel_msg.angular.y = 0
        vel_msg.angular.z = vel[2]
        self.robot_base_vel_ctrl_publisher.publish(vel_msg)

    def get_frame(self):
        if (
            not self.args.use_camera_depth
            and not self.args.use_camera_point_cloud
            and not self.args.use_camera_color_depth_to_point_cloud
        ):
            self.all_config_exist = True
        while rclpy.ok() and not self.all_config_exist:
            self.all_config_exist = True
            if any(item is None for item in self.camera_color_intrinsics):
                self.all_config_exist = False
                print("camera color intrinsic config not exist")
            if any(item is None for item in self.camera_depth_intrinsics):
                self.all_config_exist = False
                print("camera depth intrinsic config not exist")
            if not self.args.use_camera_color_depth_to_point_cloud and any(item is None for item in self.camera_point_cloud_intrinsics):
                self.all_config_exist = False
                print("camera point cloud intrinsic config not exist")
            if any(item is None for item in self.camera_color_extrinsics):
                self.all_config_exist = False
                print("camera color extrinsic config not exist")
            if any(item is None for item in self.camera_depth_extrinsics):
                self.all_config_exist = False
                print("camera depth extrinsic config not exist")
            if not self.args.use_camera_color_depth_to_point_cloud and any(item is None for item in self.camera_point_cloud_extrinsics):
                self.all_config_exist = False
                print("camera point cloud extrinsic config not exist")
            time.sleep(1.0)

        camera_colors = [self.camera_color_deques[i].right() for i in range(len(self.args.camera_color_names))]
        camera_depths = [self.camera_depth_deques[i].right() for i in range(len(self.args.camera_depth_names))]
        camera_point_clouds = [self.camera_point_cloud_deques[i].right() for i in range(len(self.args.camera_point_cloud_names))] if not self.args.use_camera_color_depth_to_point_cloud else []
        arm_joint_states = [self.arm_joint_state_deques[i].right() for i in range(len(self.args.arm_joint_state_names))]
        arm_end_poses = [self.arm_end_pose_deques[i].right() for i in range(len(self.args.arm_end_pose_names))]
        robot_base_vels = [self.robot_base_vel_deques[i].right() for i in range(len(self.args.robot_base_vel_names))]
        frame_time = max([rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds / 1e9 for msg in
                          (camera_colors + camera_depths +camera_point_clouds + arm_joint_states +
                           arm_end_poses + robot_base_vels)])
        for i in range(len(self.args.camera_color_names)):
            closer_time_diff = math.inf
            while (self.camera_color_deques[i].size() > 0 and
                   abs(rclpy.time.Time.from_msg(self.camera_color_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time) <= closer_time_diff):
                closer_time_diff = abs(rclpy.time.Time.from_msg(self.camera_color_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time)
                camera_colors[i] = self.camera_color_deques[i].popleft()
        for i in range(len(self.args.camera_depth_names)):
            closer_time_diff = math.inf
            while (self.camera_depth_deques[i].size() > 0 and
                   abs(rclpy.time.Time.from_msg(self.camera_depth_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time) <= closer_time_diff):
                closer_time_diff = abs(rclpy.time.Time.from_msg(self.camera_depth_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time)
                camera_depths[i] = self.camera_depth_deques[i].popleft()
        if not self.args.use_camera_color_depth_to_point_cloud:
            for i in range(len(self.args.camera_point_cloud_names)):
                closer_time_diff = math.inf
                while (self.camera_point_cloud_deques[i].size() > 0 and
                    abs(rclpy.time.Time.from_msg(self.camera_point_cloud_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time) <= closer_time_diff):
                    closer_time_diff = abs(rclpy.time.Time.from_msg(self.camera_point_cloud_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time)
                    camera_point_clouds[i] = self.camera_point_cloud_deques[i].popleft()
        for i in range(len(self.args.arm_joint_state_names)):
            closer_time_diff = math.inf
            while (self.arm_joint_state_deques[i].size() > 0 and
                   abs(rclpy.time.Time.from_msg(self.arm_joint_state_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time) <= closer_time_diff):
                closer_time_diff = abs(rclpy.time.Time.from_msg(self.arm_joint_state_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time)
                arm_joint_states[i] = self.arm_joint_state_deques[i].popleft()
        for i in range(len(self.args.arm_end_pose_names)):
            closer_time_diff = math.inf
            while (self.arm_end_pose_deques[i].size() > 0 and
                   abs(rclpy.time.Time.from_msg(self.arm_end_pose_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time) <= closer_time_diff):
                closer_time_diff = abs(rclpy.time.Time.from_msg(self.arm_end_pose_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time)
                arm_end_poses[i] = self.arm_end_pose_deques[i].popleft()
        for i in range(len(self.args.robot_base_vel_names)):
            closer_time_diff = math.inf
            while (self.robot_base_vel_deques[i].size() > 0 and
                   abs(rclpy.time.Time.from_msg(self.robot_base_vel_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time) <= closer_time_diff):
                closer_time_diff = abs(rclpy.time.Time.from_msg(self.robot_base_vel_deques[i].left().header.stamp).nanoseconds / 1e9 - frame_time)
                robot_base_vels[i] = self.robot_base_vel_deques[i].popleft()

        # for i in range(len(self.args.camera_color_names)):
        #     while rclpy.time.Time.from_msg(self.camera_color_deques[i].left().header.stamp).nanoseconds / 1e9 < frame_time:
        #         self.camera_color_deques[i].popleft()
        #     camera_colors[i] = self.camera_color_deques[i].popleft()
        # for i in range(len(self.args.camera_depth_names)):
        #     while rclpy.time.Time.from_msg(self.camera_depth_deques[i].left().header.stamp).nanoseconds / 1e9 < frame_time:
        #         self.camera_depth_deques[i].popleft()
        #     camera_depths[i] = self.camera_depth_deques[i].popleft()
        # if not self.args.use_camera_color_depth_to_point_cloud:
        #     for i in range(len(self.args.camera_point_cloud_names)):
        #         while rclpy.time.Time.from_msg(self.camera_point_cloud_deques[i].left().header.stamp).nanoseconds / 1e9 < frame_time:
        #             self.camera_point_cloud_deques[i].popleft()
        #         camera_point_clouds[i] = self.camera_point_cloud_deques[i].popleft()
        # for i in range(len(self.args.arm_joint_state_names)):
        #     while rclpy.time.Time.from_msg(self.arm_joint_state_deques[i].left().header.stamp).nanoseconds / 1e9 < frame_time:
        #         self.arm_joint_state_deques[i].popleft()
        #     arm_joint_states[i] = self.arm_joint_state_deques[i].popleft()
        # for i in range(len(self.args.arm_end_pose_names)):
        #     while rclpy.time.Time.from_msg(self.arm_end_pose_deques[i].left().header.stamp).nanoseconds / 1e9 < frame_time:
        #         self.arm_end_pose_deques[i].popleft()
        #     arm_end_poses[i] = self.arm_end_pose_deques[i].popleft()
        # for i in range(len(self.args.robot_base_vel_names)):
        #     while rclpy.time.Time.from_msg(self.robot_base_vel_deques[i].left().header.stamp).nanoseconds / 1e9 < frame_time:
        #         self.robot_base_vel_deques[i].popleft()
        #     robot_base_vels[i] = self.robot_base_vel_deques[i].popleft()

        if len(self.camera_color_history_list) == 0:
            for i in range(self.args.obs_history_num):
                self.camera_color_history_list.append(camera_colors)
        self.camera_color_history_list.append(camera_colors)
        self.camera_color_history_list = self.camera_color_history_list[-self.args.obs_history_num:]

        if len(self.camera_depth_history_list) == 0:
            for i in range(self.args.obs_history_num):
                self.camera_depth_history_list.append(camera_depths)
        self.camera_depth_history_list.append(camera_depths)
        self.camera_depth_history_list = self.camera_depth_history_list[-self.args.obs_history_num:]

        if len(self.camera_point_cloud_history_list) == 0:
            for i in range(self.args.obs_history_num):
                self.camera_point_cloud_history_list.append(camera_point_clouds)
        self.camera_point_cloud_history_list.append(camera_point_clouds)
        self.camera_point_cloud_history_list = self.camera_point_cloud_history_list[-self.args.obs_history_num:]

        if len(self.arm_joint_state_history_list) == 0:
            for i in range(self.args.obs_history_num):
                self.arm_joint_state_history_list.append(arm_joint_states)
        self.arm_joint_state_history_list.append(arm_joint_states)
        self.arm_joint_state_history_list = self.arm_joint_state_history_list[-self.args.obs_history_num:]

        if len(self.arm_end_pose_history_list) == 0:
            for i in range(self.args.obs_history_num):
                self.arm_end_pose_history_list.append(arm_end_poses)
        self.arm_end_pose_history_list.append(arm_end_poses)
        self.arm_end_pose_history_list = self.arm_end_pose_history_list[-self.args.obs_history_num:]

        if len(self.robot_base_vel_history_list) == 0:
            for i in range(self.args.obs_history_num):
                self.robot_base_vel_history_list.append(robot_base_vels)
        self.robot_base_vel_history_list.append(robot_base_vels)
        self.robot_base_vel_history_list = self.robot_base_vel_history_list[-self.args.obs_history_num:]

        return (self.instruction,
                self.camera_color_history_list, self.camera_depth_history_list, self.camera_point_cloud_history_list,
                self.arm_joint_state_history_list, self.arm_end_pose_history_list,
                self.robot_base_vel_history_list, self.last_ctrl_arm_end_poses)

    def check_frame(self):
        for i in range(len(self.args.camera_color_names)):
            if self.camera_color_deques[i].size() == 0:
                print(self.args.camera_color_topics[i], "has no data")
                return False
        for i in range(len(self.args.camera_depth_names)):
            if self.camera_depth_deques[i].size() == 0:
                print(self.args.camera_depth_topics[i], "has no data")
                return False
        if not self.args.use_camera_color_depth_to_point_cloud:
            for i in range(len(self.args.camera_point_cloud_names)):
                if self.camera_point_cloud_deques[i].size() == 0:
                    print(self.args.camera_point_cloud_topics[i], "has no data")
                    return False
        for i in range(len(self.args.arm_joint_state_names)):
            if self.arm_joint_state_deques[i].size() == 0:
                print(self.args.arm_joint_state_topics[i], "has no data")
                return False
        for i in range(len(self.args.arm_end_pose_names)):
            if self.arm_end_pose_deques[i].size() == 0:
                print(self.args.arm_end_pose_topics[i], "has no data")
                return False
        for i in range(len(self.args.robot_base_vel_names)):
            if self.robot_base_vel_deques[i].size() == 0:
                print(self.args.robot_base_vel_topics[i], "has no data")
                return False
        return True

    def change_inference_status(self, request, response):
        self.inference_status = request.status
        return response

    def get_inference_status(self):
        return self.inference_status

    def set_inference_status(self, status):
        self.inference_status = status


def get_arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_publish_step', action='store', type=int, help='max_publish_step', default=10000,
                        required=False)

    # 模型相关参数
    # parser.add_argument('--config_path', type=str, default="configs/base.yaml", 
    #                     help='Path to the config file')
    # parser.add_argument('--pretrained_model_name_or_path', type=str, required=True, 
    #                     help='Name or path to the pretrained model')
    # parser.add_argument('--ctrl_freq', action='store', type=int, 
    #                     help='The control frequency of the robot',
    #                     default=25, required=False)
    # parser.add_argument('--lang_embeddings_path', type=str, required=True, 
    #                     help='Path to the pre-encoded language instruction embeddings')

    # RTC引导相关参数
    parser.add_argument('--use_rtc_guidance', action='store_true', help='Use Real-Time Chunking guidance')
    parser.add_argument('--rtc_inference_delay', action='store', type=int, default=-1, help='RTC inference delay steps (-1=auto from EMA inference time)')
    parser.add_argument('--rtc_max_guidance_weight', action='store', type=float, default=5.0, help='Maximum RTC guidance weight')
    parser.add_argument('--rtc_execute_horizon', action='store', type=int, default=-1, help='RTC execute horizon (-1=use pos_lookahead_step)')
    parser.add_argument('--rtc_prefix_attention_schedule', action='store', type=str, default='exp', help='RTC prefix attention schedule')

    # 服务器连接参数
    parser.add_argument('--policy_server_host', action='store', type=str, default='127.0.0.1', help='Policy server host')
    parser.add_argument('--policy_server_port', action='store', type=int, default=8010, help='Policy server port')

    parser.add_argument('--instruction_topic', action='store', type=str, help='instruction_topic',
                        default='/instruction', required=False)

    parser.add_argument('--camera_color_names', action='store', type=str, help='camera_color_names',
                        default=['left', 'front', 'right'],
                        required=False)
    parser.add_argument('--camera_color_parent_frame_ids', action='store', type=str, help='camera_color_parent_frame_ids',
                        default=['camera_l_link', 'camera_f_link', 'camera_r_link'],
                        required=False)
    parser.add_argument('--camera_color_topics', action='store', type=str, help='camera_color_topics',
                        default=['/camera_l/color/image_raw', '/camera_f/color/image_raw', '/camera_r/color/image_raw'],
                        required=False)
    parser.add_argument('--camera_color_config_topics', action='store', type=str, help='camera_color_config_topics',
                        default=['/camera_l/color/camera_info', '/camera_f/color/camera_info', '/camera_r/color/camera_info'],
                        required=False)
    parser.add_argument('--camera_depth_names', action='store', type=str, help='camera_depth_names',
                        default=[],
                        required=False)
    parser.add_argument('--camera_depth_parent_frame_ids', action='store', type=str, help='camera_depth_parent_frame_ids',
                        default=[],
                        required=False)
    parser.add_argument('--camera_depth_topics', action='store', type=str, help='camera_depth_topics',
                        default=[],
                        required=False)
    parser.add_argument('--camera_depth_config_topics', action='store', type=str, help='camera_depth_config_topics',
                        default=[],
                        required=False)
    parser.add_argument('--use_camera_color_depth_to_point_cloud', action='store', type=bool, help='use_camera_color_depth_to_point_cloud',
                        default=False,
                        required=False)
    parser.add_argument('--camera_point_cloud_names', action='store', type=str, help='camera_point_cloud_names',
                        default=[],
                        required=False)
    parser.add_argument('--camera_point_cloud_parent_frame_ids', action='store', type=str, help='camera_point_cloud_parent_frame_ids',
                        default=[],
                        required=False)
    parser.add_argument('--camera_point_cloud_topics', action='store', type=str, help='camera_point_cloud_topics',
                        default=[],
                        required=False)
    parser.add_argument('--camera_point_cloud_config_topics', action='store', type=str, help='camera_point_cloud_config_topics',
                        default=[],
                        required=False)
    parser.add_argument('--arm_joint_state_names', action='store', type=str, help='arm_joint_state_names',
                        default=['left', 'right'],
                        required=False)
    parser.add_argument('--arm_joint_state_topics', action='store', type=str, help='arm_joint_state_topics',
                        default=['/puppet/joint_left', '/puppet/joint_right'],
                        #default=['/joint_states_single_l', '/joint_states_single_r'],
                        required=False)
    parser.add_argument('--arm_end_pose_names', action='store', type=str, help='arm_end_pose_names',
                        default=[],
                        required=False)
    parser.add_argument('--arm_end_pose_topics', action='store', type=str, help='arm_end_pose_topics',
                        default=[],
                        required=False)
    parser.add_argument('--robot_base_vel_names', action='store', type=str, help='robot_base_vel_names',
                        default=[],
                        required=False)
    parser.add_argument('--robot_base_vel_topics', action='store', type=str, help='robot_base_vel_topics',
                        default=[],
                        required=False)
    parser.add_argument('--arm_joint_state_ctrl_topics', action='store', type=str, help='arm_joint_state_ctrl_topics',
                        default=['/joint_left_states', '/joint_right_states'],
                        required=False)
    parser.add_argument('--arm_end_pose_ctrl_topics', action='store', type=str, help='arm_end_pose_ctrl_topics',
                        default=[],
                        required=False)
    parser.add_argument('--robot_base_vel_ctrl_topic', action='store', type=str, help='robot_base_vel_ctrl_topic',
                        default='/cmd_vel',
                        required=False)
    parser.add_argument('--gripper_offset', nargs='+', action='store', type=float, help='gripper_offset', default=[0, 0], required=False)

    parser.add_argument('--use_camera_color', action='store', type=bool, help='use_camera_color', default=True, required=False)
    parser.add_argument('--use_camera_depth', action='store', type=bool, help='use_camera_depth', default=False, required=False)
    parser.add_argument('--use_camera_point_cloud', action='store', type=bool, help='use_camera_point_cloud', default=False, required=False)
    parser.add_argument('--use_camera_point_cloud_rgb', action='store', type=bool, help='use_camera_point_cloud_rgb', default=True, required=False)
    parser.add_argument('--use_robot_base', action='store', type=int, help='use_robot_base', default=0, required=False)
    parser.add_argument('--robot_base_dim', action='store', type=int, help='robot_base_dim', default=3, required=False)
    parser.add_argument('--use_arm_joint_state', action='store', type=int, help='use_arm_joint_state', default=3, required=False)
    parser.add_argument('--arm_joint_state_dim', action='store', type=int, help='arm_joint_state_dim', default=7, required=False)
    parser.add_argument('--use_arm_end_pose', action='store', type=int, help='use_arm_end_pose', default=0, required=False)
    parser.add_argument('--arm_end_pose_dim', action='store', type=int, help='arm_end_pose_dim', default=7, required=False)
    parser.add_argument('--use_arm_end_pose_incre', action='store', type=bool, help='use_arm_end_pose_incre', default=False, required=False)
    parser.add_argument('--use_pose6d', action='store', type=bool, help='use_pose6d', default=True, required=False)
    parser.add_argument('--use_row_pose6d', action='store', type=bool, help='use_row_pose6d', default=False, required=False)
    parser.add_argument('--arm_base_link_in_world', action='store', type=float, help='arm_base_link_in_world', default=[[0, 0, 0, 0, 0, 0], [0, -0.5, 0, 0, 0, 0]], required=False)

    parser.add_argument('--obs_history_num', action='store', type=int, help='obs_history_num', default=1, required=False)
    parser.add_argument('--use_instruction', action='store', type=bool, help='use_instruction', default=False, required=False)
    parser.add_argument('--instruction', action='store', type=str, help='instruction',
                        default='null', required=False)
    parser.add_argument('--camera_point_cloud_point_num', action='store', type=int, help='camera_point_cloud_point_num', default=5000, required=False)
    parser.add_argument('--camera_point_cloud_voxel_size', action='store', type=float, help='camera_point_cloud_voxel_size', default=0.01, required=False)
    parser.add_argument('--use_farthest_point_down_sample', action='store', type=bool, help='use_farthest_point_down_sample', default=False, required=False)

    parser.add_argument('--aloha_inference_status_service', action='store', type=str,
                        help='aloha_inference_status_service',
                        default='/aloha/inference_status_service', required=False)
    parser.add_argument('--pos_lookahead_step', action='store', type=int,
                        help='pos_lookahead_step (defaults to 15 with --use_rtc_guidance, else 50)',
                        default=None, required=False)
    parser.add_argument('--chunk_size', action='store', type=int, help='chunk_size',
                        default=50, required=False)
    parser.add_argument('--arm_steps_length', action='store', type=float, help='arm_steps_length',
                        default=[0.0015, 0.0015, 0.0015, 0.0015, 0.0015, 0.0015, 0.03], required=False)
    parser.add_argument('--robot_base_steps_length', action='store', type=float, help='robot_base_steps_length',
                        default=[0.1, 0.1], required=False)
    parser.add_argument('--asynchronous_inference', action='store', type=bool, help='asynchronous_inference',
                        default=True, required=False)
    parser.add_argument('--preemptive_publishing', action='store', type=bool, help='preemptive_publishing',
                        default=False, required=False)
    parser.add_argument('--blocking_publish', action='store', type=bool, help='blocking_publish',
                        default=True, required=False)
    parser.add_argument('--dry_run', action='store_true', help='Run inference without moving or publishing to robot topics')
    parser.add_argument('--skip_init_pose', action='store_true', help='Skip moving arms to hardcoded joint_state0 on startup')
    parser.add_argument('--pad_to_1280x720', action='store_true', help='Pad/crop camera images to 1280x720 before resize_with_pad')
    parser.add_argument('--gripper_clip_min', action='store', type=float, default=0.0, help='Minimum gripper command clamp')
    parser.add_argument('--gripper_clip_max', action='store', type=float, default=0.075, help='Maximum gripper command clamp (<=0 disables upper clamp)')
    parser.add_argument('--ctrl_freq', action='store', type=float, default=30.0, help='Target action execution rate in Hz')
    parser.add_argument('--prefetch_steps', action='store', type=int, default=-1, help='Lead steps ahead of target chunk switch to trigger next async inference (-1=auto from EMA inference time)')
    parser.add_argument('--chunk_blend_steps', action='store', type=int, default=None, help='Steps over which to linearly blend from remaining old chunk to newly arrived chunk (0=disable; defaults to 0 with --use_rtc_guidance, else 4)')
    parser.add_argument('--new_action_smooth_step', action='store', type=int, default=0, help='Optional fixed 200 Hz sub-step ramp on chunk switch (0=disable legacy 250ms crawl)')
    parser.add_argument('--temporal_ensemble_k', action='store', type=float, default=None, help='Exponential decay rate for ACT-style temporal ensembling across overlapping chunks (<0 disables; defaults to -1.0 with --use_rtc_guidance, else 0.12)')
    parser.add_argument('--temporal_ensemble_max_chunks', action='store', type=int, default=3, help='Maximum number of recent overlapping chunks retained in the temporal ensemble buffer')
    parser.add_argument('--max_joint_delta', action='store', type=float, default=0.05, help='Max allowed per-step arm joint delta in radians before velocity-limited smoothing (<=0 disables moderate clamping)')

    args = parser.parse_args(argv)
    args.pos_lookahead_step_explicit = args.pos_lookahead_step is not None
    args.chunk_blend_steps_explicit = args.chunk_blend_steps is not None
    args.temporal_ensemble_k_explicit = args.temporal_ensemble_k is not None
    if args.pos_lookahead_step is None:
        args.pos_lookahead_step = 15 if args.use_rtc_guidance else 50
    if args.use_rtc_guidance and args.pos_lookahead_step >= args.chunk_size - 5:
        print(
            f"[WARN] --pos_lookahead_step={args.pos_lookahead_step} is large relative to "
            f"--chunk_size={args.chunk_size} under --use_rtc_guidance; RTC requires d < s << H - d "
            f"(recommended: 10-20).",
            flush=True,
        )
    if args.chunk_blend_steps is None:
        args.chunk_blend_steps = 0 if args.use_rtc_guidance else 4
    if args.temporal_ensemble_k is None:
        args.temporal_ensemble_k = -1.0 if args.use_rtc_guidance else 0.12
    return args


def main():
    args = get_arguments()
    rclpy.init()
    ros_operator = RosOperator(args)
    try:
        rclpy.spin(ros_operator)
    except Exception:
        pass
    finally:
        ros_operator.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
