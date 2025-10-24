#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时视频预测脚本
在视频播放过程中实时显示关键点、预测结果和置信度
"""

import cv2
import numpy as np
import mediapipe as mp
import argparse
import os
import joblib
import time
from PIL import Image, ImageDraw, ImageFont
import threading
from collections import deque


class RealtimeVideoPredictor:
    def __init__(self, model_path, buffer_size=30):
        """
        初始化实时视频预测器
        
        Args:
            model_path (str): 训练好的模型路径
            buffer_size (int): 关键点缓冲区大小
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
            static_image_mode=False,  # 实时模式
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # 关键点缓冲区
        self.buffer_size = buffer_size
        self.keypoints_buffer = deque(maxlen=buffer_size)
        self.last_valid_keypoints = None
        
        # 预测结果
        self.current_prediction = "未知"
        self.current_confidence = 0.0
        self.prediction_history = deque(maxlen=10)  # 保存最近10次预测
        
        # 字体设置
        self.setup_fonts()
        
    def setup_fonts(self):
        """设置中文字体"""
        try:
            self.font_large = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 24)
            self.font_medium = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 18)
            self.font_small = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 14)
        except:
            try:
                self.font_large = ImageFont.truetype("/System/Library/Fonts/STHeiti Light.ttc", 24)
                self.font_medium = ImageFont.truetype("/System/Library/Fonts/STHeiti Light.ttc", 18)
                self.font_small = ImageFont.truetype("/System/Library/Fonts/STHeiti Light.ttc", 14)
            except:
                self.font_large = ImageFont.load_default()
                self.font_medium = ImageFont.load_default()
                self.font_small = ImageFont.load_default()
    
    def extract_keypoints_from_frame(self, frame):
        """
        从单帧中提取关键点
        
        Args:
            frame: 输入帧
            
        Returns:
            np.array: 关键点数组 (33, 3) 或 None
        """
        # 转换为RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 提取关键点
        results = self.pose.process(rgb_frame)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            return keypoints
        else:
            return None
    
    def normalize_keypoints(self, keypoints):
        """
        对关键点进行归一化
        
        Args:
            keypoints: 关键点数组 (33, 3)
            
        Returns:
            np.array: 归一化后的关键点数组
        """
        if keypoints is None:
            return None
            
        normalized_keypoints = keypoints.copy()
        
        # 计算躯干长度
        left_shoulder = keypoints[11]
        right_shoulder = keypoints[12]
        left_hip = keypoints[23]
        right_hip = keypoints[24]
        
        shoulder_center = (left_shoulder + right_shoulder) / 2
        hip_center = (left_hip + right_hip) / 2
        torso_length = np.linalg.norm(shoulder_center - hip_center)
        
        if torso_length > 0:
            normalized_keypoints = keypoints / torso_length
        
        return normalized_keypoints
    
    def aggregate_features(self, keypoints_array):
        """
        聚合特征
        
        Args:
            keypoints_array: 关键点数组 (num_frames, 33, 3)
            
        Returns:
            np.array: 特征向量
        """
        if len(keypoints_array) == 0:
            return None
            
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
    
    def predict_from_buffer(self):
        """
        基于缓冲区中的关键点进行预测
        
        Returns:
            dict: 预测结果
        """
        if len(self.keypoints_buffer) < 5:  # 至少需要5帧才能预测
            return None
            
        # 转换为numpy数组
        keypoints_array = np.array(list(self.keypoints_buffer))
        
        # 聚合特征
        features = self.aggregate_features(keypoints_array)
        if features is None:
            return None
            
        # 标准化特征
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # 预测
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        result = {
            'prediction': prediction,
            'probabilities': dict(zip(self.classes, probabilities)),
            'confidence': max(probabilities)
        }
        
        return result
    
    def draw_chinese_text(self, image, prediction, confidence, fps=None):
        """
        使用PIL在图像上绘制中文文本
        
        Args:
            image: 输入图像 (OpenCV格式)
            prediction: 预测结果
            confidence: 置信度
            fps: 帧率
            
        Returns:
            绘制了中文文本的图像 (OpenCV格式)
        """
        # 将OpenCV图像转换为PIL图像
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        draw = ImageDraw.Draw(pil_image)
        
        # 准备文本
        prediction_text = f"预测: {prediction}"
        confidence_text = f"置信度: {confidence:.3f}"
        
        # 绘制主要信息
        draw.text((10, 10), prediction_text, fill=(0, 255, 0), font=self.font_large)
        draw.text((10, 40), confidence_text, fill=(0, 255, 0), font=self.font_medium)
        
        # 绘制帧率信息
        if fps is not None:
            fps_text = f"FPS: {fps:.1f}"
            draw.text((10, 70), fps_text, fill=(255, 255, 0), font=self.font_small)
        
        # 绘制缓冲区状态
        buffer_text = f"缓冲区: {len(self.keypoints_buffer)}/{self.buffer_size}"
        draw.text((10, 90), buffer_text, fill=(255, 255, 0), font=self.font_small)
        
        # 绘制预测历史
        if len(self.prediction_history) > 0:
            history_text = "最近预测: " + ", ".join(list(self.prediction_history)[-3:])
            draw.text((10, 110), history_text, fill=(255, 255, 255), font=self.font_small)
        
        # 将PIL图像转换回OpenCV格式
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return image_bgr
    
    def draw_landmarks(self, image, landmarks):
        """
        在图像上绘制关键点
        
        Args:
            image: 输入图像
            landmarks: 关键点坐标
            
        Returns:
            绘制了关键点的图像
        """
        if landmarks is None:
            return image
            
        annotated_image = image.copy()
        
        # 绘制关键点
        for i, (x, y, z) in enumerate(landmarks):
            # 将归一化坐标转换为像素坐标
            h, w = image.shape[:2]
            px = int(x * w)
            py = int(y * h)
            
            # 绘制关键点
            cv2.circle(annotated_image, (px, py), 3, (0, 255, 0), -1)
            
            # 添加关键点编号（只显示重要关节点）
            if i in [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]:
                cv2.putText(annotated_image, str(i), (px+5, py-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return annotated_image
    
    def process_frame(self, frame):
        """
        处理单帧
        
        Args:
            frame: 输入帧
            
        Returns:
            处理后的帧
        """
        # 提取关键点
        keypoints = self.extract_keypoints_from_frame(frame)
        
        if keypoints is not None:
            # 归一化关键点
            normalized_keypoints = self.normalize_keypoints(keypoints)
            if normalized_keypoints is not None:
                self.keypoints_buffer.append(normalized_keypoints)
                self.last_valid_keypoints = normalized_keypoints.copy()
        else:
            # 使用上一帧的关键点或零向量
            if self.last_valid_keypoints is not None:
                self.keypoints_buffer.append(self.last_valid_keypoints.copy())
            else:
                zero_keypoints = np.zeros((33, 3))
                self.keypoints_buffer.append(zero_keypoints)
                self.last_valid_keypoints = zero_keypoints.copy()
        
        # 进行预测
        if len(self.keypoints_buffer) >= 5:
            result = self.predict_from_buffer()
            if result is not None:
                self.current_prediction = result['prediction']
                self.current_confidence = result['confidence']
                self.prediction_history.append(self.current_prediction)
        
        # 绘制关键点
        annotated_frame = self.draw_landmarks(frame, keypoints)
        
        # 绘制中文文本
        annotated_frame = self.draw_chinese_text(
            annotated_frame, 
            self.current_prediction, 
            self.current_confidence
        )
        
        return annotated_frame
    
    def run_realtime_prediction(self, video_path, output_path=None):
        """
        运行实时预测
        
        Args:
            video_path (str): 输入视频路径
            output_path (str): 输出视频路径（可选）
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 视频信息:")
        print(f"   - 分辨率: {width}x{height}")
        print(f"   - 帧率: {fps:.2f} FPS")
        print(f"   - 总帧数: {total_frames}")
        
        # 设置输出视频
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # 性能统计
        frame_count = 0
        start_time = time.time()
        
        print(f"🎬 开始实时预测...")
        print(f"💡 按 'q' 键退出，按 's' 键保存当前帧")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 处理帧
                processed_frame = self.process_frame(frame)
                
                # 计算实时FPS
                frame_count += 1
                if frame_count % 30 == 0:  # 每30帧更新一次FPS
                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    current_fps = frame_count / elapsed_time
                    print(f"📊 处理进度: {frame_count}/{total_frames} 帧, 实时FPS: {current_fps:.1f}")
                
                # 显示帧
                cv2.imshow('实时功夫分类预测', processed_frame)
                
                # 保存输出视频
                if out:
                    out.write(processed_frame)
                
                # 键盘控制
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("🛑 用户退出")
                    break
                elif key == ord('s'):
                    # 保存当前帧
                    save_path = f"snapshot_{int(time.time())}.png"
                    cv2.imwrite(save_path, processed_frame)
                    print(f"📸 已保存快照: {save_path}")
                elif key == ord('r'):
                    # 重置缓冲区
                    self.keypoints_buffer.clear()
                    self.prediction_history.clear()
                    self.current_prediction = "未知"
                    self.current_confidence = 0.0
                    print("🔄 已重置预测缓冲区")
        
        except KeyboardInterrupt:
            print("\n🛑 用户中断")
        
        finally:
            # 清理资源
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
            self.pose.close()
            
            # 输出统计信息
            end_time = time.time()
            total_time = end_time - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            
            print(f"\n📊 处理完成!")
            print(f"   - 处理帧数: {frame_count}")
            print(f"   - 总用时: {total_time:.2f} 秒")
            print(f"   - 平均FPS: {avg_fps:.2f}")
            
            if output_path:
                print(f"   - 输出视频: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='实时视频功夫分类预测')
    parser.add_argument('--video_path', required=True,
                       help='输入视频路径')
    parser.add_argument('--model_path', default='data/models/knn_model.pkl',
                       help='训练好的模型路径 (默认: data/models/knn_model.pkl)')
    parser.add_argument('--output_path', default=None,
                       help='输出视频路径 (可选)')
    parser.add_argument('--buffer_size', type=int, default=30,
                       help='关键点缓冲区大小 (默认: 30)')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.video_path):
        print(f"❌ 视频文件不存在: {args.video_path}")
        exit(1)
    
    if not os.path.exists(args.model_path):
        print(f"❌ 模型文件不存在: {args.model_path}")
        exit(1)
    
    print(f"🎯 开始实时预测")
    print(f"📥 视频文件: {args.video_path}")
    print(f"📥 模型文件: {args.model_path}")
    print(f"📊 缓冲区大小: {args.buffer_size}")
    
    try:
        # 创建预测器
        predictor = RealtimeVideoPredictor(args.model_path, args.buffer_size)
        
        # 运行实时预测
        predictor.run_realtime_prediction(args.video_path, args.output_path)
        
    except Exception as e:
        print(f"❌ 预测过程中出错: {e}")
        exit(1)


if __name__ == "__main__":
    main()
