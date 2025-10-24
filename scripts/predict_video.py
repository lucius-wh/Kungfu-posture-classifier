#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频预测脚本
对输入视频进行功夫分类预测
"""

import cv2
import numpy as np
import mediapipe as mp
import argparse
import os
import joblib
import tempfile
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


class VideoPredictor:
    def __init__(self, model_path):
        """
        初始化视频预测器
        
        Args:
            model_path (str): 训练好的模型路径
        """
        # 加载模型
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.classes = model_data['classes']
        self.feature_dim = model_data['feature_dim']
        
        print(f"📊 模型信息:")
        print(f"   - 特征维度: {self.feature_dim}")
        print(f"   - 类别数量: {len(self.classes)}")
        print(f"   - 类别列表: {list(self.classes)}")
        
        # 初始化MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def extract_frames_from_video(self, video_path, num_frames=30):
        """
        从视频中抽取帧
        
        Args:
            video_path (str): 视频路径
            num_frames (int): 要抽取的帧数
            
        Returns:
            list: 帧图像列表
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"📹 视频信息: {total_frames} 帧, {fps:.2f} FPS")
        
        # 计算帧索引
        if total_frames >= num_frames:
            step = total_frames // num_frames
            frame_indices = list(range(0, total_frames, step))[:num_frames]
        else:
            frame_indices = list(range(total_frames))
            if total_frames > 0:
                last_frame_idx = total_frames - 1
                while len(frame_indices) < num_frames:
                    frame_indices.append(last_frame_idx)
        
        # 抽取帧
        frames = []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # 调整图像大小
                height, width = frame.shape[:2]
                if width > 640:
                    scale = 640 / width
                    new_width = 640
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                frames.append(frame)
            else:
                print(f"⚠️  无法读取第 {frame_idx} 帧")
        
        cap.release()
        print(f"✅ 成功抽取 {len(frames)} 帧")
        return frames
    
    def extract_keypoints_from_frames(self, frames):
        """
        从帧中提取关键点
        
        Args:
            frames (list): 帧图像列表
            
        Returns:
            np.array: 关键点数组 (num_frames, 33, 3)
        """
        keypoints_list = []
        last_valid_keypoints = None
        
        print("🔍 开始提取关键点...")
        
        for i, frame in enumerate(frames):
            # 转换为RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # 提取关键点
            results = self.pose.process(rgb_frame)
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
                keypoints_list.append(keypoints)
                last_valid_keypoints = keypoints.copy()
                print(f"✅ 帧 {i+1}/{len(frames)}: 检测到关键点")
            else:
                # 使用填充策略
                if last_valid_keypoints is not None:
                    keypoints_list.append(last_valid_keypoints.copy())
                    print(f"⚠️  帧 {i+1}/{len(frames)}: 使用上一帧关键点")
                else:
                    zero_keypoints = np.zeros((33, 3))
                    keypoints_list.append(zero_keypoints)
                    last_valid_keypoints = zero_keypoints.copy()
                    print(f"⚠️  帧 {i+1}/{len(frames)}: 使用零向量")
        
        keypoints_array = np.array(keypoints_list)
        print(f"📊 关键点数组形状: {keypoints_array.shape}")
        return keypoints_array
    
    def normalize_keypoints(self, keypoints_array):
        """
        对关键点进行归一化
        
        Args:
            keypoints_array (np.array): 关键点数组 (num_frames, 33, 3)
            
        Returns:
            np.array: 归一化后的关键点数组
        """
        normalized_keypoints = keypoints_array.copy()
        
        for frame_idx in range(keypoints_array.shape[0]):
            frame_keypoints = keypoints_array[frame_idx]
            
            # 计算躯干长度
            left_shoulder = frame_keypoints[11]
            right_shoulder = frame_keypoints[12]
            left_hip = frame_keypoints[23]
            right_hip = frame_keypoints[24]
            
            shoulder_center = (left_shoulder + right_shoulder) / 2
            hip_center = (left_hip + right_hip) / 2
            torso_length = np.linalg.norm(shoulder_center - hip_center)
            
            if torso_length > 0:
                normalized_keypoints[frame_idx] = frame_keypoints / torso_length
        
        return normalized_keypoints
    
    def aggregate_features(self, keypoints_array):
        """
        聚合特征
        
        Args:
            keypoints_array (np.array): 关键点数组 (num_frames, 33, 3)
            
        Returns:
            np.array: 特征向量
        """
        num_frames, num_landmarks, num_coords = keypoints_array.shape
        
        # 计算均值特征
        mean_features = np.mean(keypoints_array, axis=0)
        
        # 计算标准差特征
        std_features = np.std(keypoints_array, axis=0)
        
        # 计算速度特征
        if num_frames > 1:
            frame_diffs = np.diff(keypoints_array, axis=0)
            velocity_features = np.mean(np.abs(frame_diffs), axis=0)
        else:
            velocity_features = np.zeros_like(mean_features)
        
        # 组合特征
        features = np.concatenate([
            mean_features.flatten(),
            std_features.flatten(),
            velocity_features.flatten()
        ])
        
        return features
    
    def predict_video(self, video_path, visualize=False, output_dir=None):
        """
        预测视频的功夫类别
        
        Args:
            video_path (str): 视频路径
            visualize (bool): 是否保存可视化结果
            output_dir (str): 可视化输出目录
            
        Returns:
            dict: 预测结果
        """
        print(f"🎬 开始处理视频: {video_path}")
        
        # 抽取帧
        frames = self.extract_frames_from_video(video_path)
        
        # 提取关键点
        keypoints_array = self.extract_keypoints_from_frames(frames)
        
        # 归一化关键点
        normalized_keypoints = self.normalize_keypoints(keypoints_array)
        
        # 聚合特征
        features = self.aggregate_features(normalized_keypoints)
        
        # 标准化特征
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # 预测
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        # 获取邻居信息
        distances, indices = self.model.kneighbors(features_scaled)
        
        result = {
            'prediction': prediction,
            'probabilities': dict(zip(self.classes, probabilities)),
            'confidence': max(probabilities),
            'neighbor_distances': distances[0],
            'neighbor_indices': indices[0]
        }
        
        print(f"🎯 预测结果:")
        print(f"   - 预测类别: {prediction}")
        print(f"   - 置信度: {result['confidence']:.4f}")
        print(f"   - 各类别概率:")
        for class_name, prob in result['probabilities'].items():
            print(f"     {class_name}: {prob:.4f}")
        
        # 可视化
        if visualize:
            self.visualize_prediction(frames, keypoints_array, result, output_dir)
        
        return result
    
    def visualize_prediction(self, frames, keypoints_array, result, output_dir):
        """
        可视化预测结果
        
        Args:
            frames (list): 帧图像列表
            keypoints_array (np.array): 关键点数组
            result (dict): 预测结果
            output_dir (str): 输出目录
        """
        if output_dir is None:
            output_dir = "prediction_visualization"
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"🎨 生成可视化结果...")
        
        # 在每帧上绘制关键点和预测结果
        for i, (frame, keypoints) in enumerate(zip(frames, keypoints_array)):
            # 绘制关键点
            annotated_frame = self.draw_landmarks(frame, keypoints)
            
            # 使用PIL绘制中文文本
            annotated_frame = self.draw_chinese_text(annotated_frame, result)
            
            # 保存可视化帧
            frame_path = os.path.join(output_dir, f"frame_{i:03d}.png")
            cv2.imwrite(frame_path, annotated_frame)
        
        print(f"📊 可视化结果已保存到: {output_dir}")
    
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
    
    def draw_chinese_text(self, image, result):
        """
        使用PIL在图像上绘制中文文本
        
        Args:
            image: 输入图像 (OpenCV格式)
            result: 预测结果
            
        Returns:
            绘制了中文文本的图像 (OpenCV格式)
        """
        # 将OpenCV图像转换为PIL图像
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        draw = ImageDraw.Draw(pil_image)
        
        # 尝试加载中文字体，如果失败则使用默认字体
        try:
            # 在macOS上尝试使用系统字体
            font_large = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 24)
            font_small = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 18)
        except:
            try:
                # 尝试其他常见的中文字体
                font_large = ImageFont.truetype("/System/Library/Fonts/STHeiti Light.ttc", 24)
                font_small = ImageFont.truetype("/System/Library/Fonts/STHeiti Light.ttc", 18)
            except:
                # 如果都失败，使用默认字体（可能不支持中文）
                font_large = ImageFont.load_default()
                font_small = ImageFont.load_default()
        
        # 准备文本
        prediction_text = f"预测: {result['prediction']}"
        confidence_text = f"置信度: {result['confidence']:.3f}"
        
        # 绘制文本
        draw.text((10, 10), prediction_text, fill=(0, 255, 0), font=font_large)
        draw.text((10, 40), confidence_text, fill=(0, 255, 0), font=font_small)
        
        # 将PIL图像转换回OpenCV格式
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return image_bgr
    
    def close(self):
        """关闭姿态检测器"""
        self.pose.close()


def main():
    parser = argparse.ArgumentParser(description='预测视频的功夫类别')
    parser.add_argument('--video_path', required=True,
                       help='输入视频路径')
    parser.add_argument('--model_path', default='models/knn_model.pkl',
                       help='训练好的模型路径 (默认: models/knn_model.pkl)')
    parser.add_argument('--visualize', type=bool, default=False,
                       help='是否生成可视化结果 (默认: False)')
    parser.add_argument('--output_dir', default='prediction_output',
                       help='可视化输出目录 (默认: prediction_output)')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.video_path):
        print(f"❌ 视频文件不存在: {args.video_path}")
        exit(1)
    
    if not os.path.exists(args.model_path):
        print(f"❌ 模型文件不存在: {args.model_path}")
        exit(1)
    
    print(f"🎯 开始预测视频")
    print(f"📥 视频文件: {args.video_path}")
    print(f"📥 模型文件: {args.model_path}")
    print(f"🎨 可视化: {args.visualize}")
    
    try:
        # 创建预测器
        predictor = VideoPredictor(args.model_path)
        
        # 预测视频
        result = predictor.predict_video(
            args.video_path, 
            visualize=args.visualize,
            output_dir=args.output_dir
        )
        
        # 输出最终结果
        print(f"\n🎊 预测完成!")
        print(f"🏆 最终预测: {result['prediction']}")
        print(f"📊 置信度: {result['confidence']:.4f}")
        
        if args.visualize:
            print(f"🎨 可视化结果已保存到: {args.output_dir}")
        
        predictor.close()
        
    except Exception as e:
        print(f"❌ 预测过程中出错: {e}")
        exit(1)


if __name__ == "__main__":
    main()
