#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关键点提取脚本
使用MediaPipe从图像帧中提取人体姿态关键点
"""

import cv2
import numpy as np
import mediapipe as mp

import argparse
import os
import glob
from pathlib import Path


class PoseExtractor:
    def __init__(self, min_detection_confidence=0.5, static_image_mode=True):
        """
        初始化姿态提取器
        
        Args:
            min_detection_confidence (float): 最小检测置信度
            static_image_mode (bool): 是否使用静态图像模式
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
    def extract_keypoints_from_image(self, image):
        """
        从单张图像中提取关键点
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            np.array: 关键点坐标 (33, 3) 或 None
        """
        # 转换为RGB格式
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 处理图像
        results = self.pose.process(rgb_image)
        
        if results.pose_landmarks:
            # 提取33个关键点的坐标
            landmarks = results.pose_landmarks.landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            return keypoints
        else:
            return None
    
    def draw_landmarks(self, image, landmarks):
        """
        在图像上绘制关键点
        
        Args:
            image: 输入图像
            landmarks: 关键点坐标
            
        Returns:
            绘制了关键点的图像
        """
        annotated_image = image.copy()
        
        # 直接绘制关键点，不使用PoseLandmarks对象
        for i, (x, y, z) in enumerate(landmarks):
            # 将归一化坐标转换为像素坐标
            h, w = image.shape[:2]
            px = int(x * w)
            py = int(y * h)
            
            # 绘制关键点
            cv2.circle(annotated_image, (px, py), 3, (0, 255, 0), -1)
            
            # 添加关键点编号
            cv2.putText(annotated_image, str(i), (px+5, py-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return annotated_image
    
    def close(self):
        """关闭姿态检测器"""
        self.pose.close()


def extract_keypoints_from_frames(frames_dir, output_npy, visualize=False):
    """
    从帧目录中提取关键点
    
    Args:
        frames_dir (str): 帧图像目录
        output_npy (str): 输出npy文件路径
        visualize (bool): 是否保存可视化图像
    """
    # 检查输入目录
    if not os.path.exists(frames_dir):
        print(f"❌ 帧目录不存在: {frames_dir}")
        return False
    
    # 获取所有图像文件
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(frames_dir, ext)))
        image_files.extend(glob.glob(os.path.join(frames_dir, ext.upper())))
    
    # 按文件名排序
    image_files.sort()
    
    if not image_files:
        print(f"❌ 在 {frames_dir} 中未找到图像文件")
        return False
    
    print(f"📁 找到 {len(image_files)} 个图像文件")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_npy), exist_ok=True)
    
    # 创建可视化输出目录
    vis_dir = None
    if visualize:
        vis_dir = os.path.join(frames_dir, '_vis')
        os.makedirs(vis_dir, exist_ok=True)
        print(f"🎨 可视化图像将保存到: {vis_dir}")
    
    # 初始化姿态提取器
    extractor = PoseExtractor()
    
    try:
        # 存储所有关键点
        all_keypoints = []
        last_valid_keypoints = None
        
        print("🔍 开始提取关键点...")
        
        for i, image_path in enumerate(image_files):
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                print(f"⚠️  无法读取图像: {image_path}")
                continue
            
            # 调整图像大小以加速处理
            height, width = image.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = 640
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height))
            
            # 提取关键点
            keypoints = extractor.extract_keypoints_from_image(image)
            
            if keypoints is not None:
                # 成功检测到关键点
                all_keypoints.append(keypoints)
                last_valid_keypoints = keypoints.copy()
                print(f"✅ 帧 {i+1}/{len(image_files)}: 检测到关键点")
            else:
                # 检测失败，使用填充策略
                if last_valid_keypoints is not None:
                    # 使用上一帧的关键点
                    all_keypoints.append(last_valid_keypoints.copy())
                    print(f"⚠️  帧 {i+1}/{len(image_files)}: 检测失败，使用上一帧关键点")
                else:
                    # 第一帧失败，使用零向量
                    zero_keypoints = np.zeros((33, 3))
                    all_keypoints.append(zero_keypoints)
                    last_valid_keypoints = zero_keypoints.copy()
                    print(f"⚠️  帧 {i+1}/{len(image_files)}: 检测失败，使用零向量")
            
            # 可视化
            if visualize:
                # 使用检测到的关键点或填充的关键点进行绘制
                current_keypoints = all_keypoints[-1]
                annotated_image = extractor.draw_landmarks(image, current_keypoints)
                
                # 保存可视化图像
                vis_filename = f"vis_{i:03d}.png"
                vis_path = os.path.join(vis_dir, vis_filename)
                cv2.imwrite(vis_path, annotated_image)
        
        # 转换为numpy数组
        keypoints_array = np.array(all_keypoints)
        print(f"📊 关键点数组形状: {keypoints_array.shape}")
        
        # 保存关键点数据
        np.save(output_npy, keypoints_array)
        print(f"💾 关键点数据已保存到: {output_npy}")
        
        # 打印统计信息
        valid_detections = sum(1 for kp in all_keypoints if not np.allclose(kp, 0))
        print(f"📈 统计信息:")
        print(f"   - 总帧数: {len(all_keypoints)}")
        print(f"   - 成功检测: {valid_detections}")
        print(f"   - 检测失败: {len(all_keypoints) - valid_detections}")
        print(f"   - 成功率: {valid_detections/len(all_keypoints)*100:.1f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ 提取关键点时出错: {e}")
        return False
    
    finally:
        extractor.close()


def main():
    parser = argparse.ArgumentParser(description='从图像帧中提取人体姿态关键点')
    parser.add_argument('--frames_dir', required=True,
                       help='帧图像目录路径')
    parser.add_argument('--out_npy', required=True,
                       help='输出npy文件路径')
    parser.add_argument('--visualize', type=bool, default=False,
                       help='是否保存可视化图像 (默认: False)')
    
    args = parser.parse_args()
    
    print(f"🎯 开始处理帧目录: {args.frames_dir}")
    print(f"💾 输出文件: {args.out_npy}")
    print(f"🎨 可视化: {args.visualize}")
    
    success = extract_keypoints_from_frames(
        args.frames_dir, 
        args.out_npy, 
        args.visualize
    )
    
    if success:
        print("🎉 关键点提取完成!")
    else:
        print("❌ 关键点提取失败!")
        exit(1)


if __name__ == "__main__":
    main()
