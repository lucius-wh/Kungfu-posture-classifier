#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频抽帧脚本
从视频文件中抽取固定数量的帧并保存为PNG图片
"""

import cv2
import numpy as np

import argparse
import os
import glob
from pathlib import Path


def extract_frames_from_video(video_path, output_dir, num_frames=30):
    """
    从单个视频文件中抽取指定数量的帧
    
    Args:
        video_path (str): 视频文件路径
        output_dir (str): 输出目录
        num_frames (int): 要抽取的帧数
    
    Returns:
        bool: 是否成功
    """
    try:
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ 无法打开视频文件: {video_path}")
            return False
        
        # 获取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"📹 视频信息: {total_frames} 帧, {fps:.2f} FPS, {duration:.2f}秒")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取视频文件名（不含扩展名）作为前缀
        video_name = Path(video_path).stem
        
        if total_frames >= num_frames:
            # 均匀采样
            step = total_frames // num_frames
            frame_indices = list(range(0, total_frames, step))[:num_frames]
        else:
            # 先取所有帧，然后重复最后一帧
            frame_indices = list(range(total_frames))
            # 重复最后一帧直到达到目标数量
            if total_frames > 0:
                last_frame_idx = total_frames - 1
                while len(frame_indices) < num_frames:
                    frame_indices.append(last_frame_idx)
        
        print(f"🎯 将抽取 {len(frame_indices)} 帧")
        
        # 抽取帧
        extracted_count = 0
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # 调整图像大小以加速后续处理
                height, width = frame.shape[:2]
                if width > 640:
                    scale = 640 / width
                    new_width = 640
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # 保存帧
                frame_filename = f"{video_name}_frame_{i:03d}.png"
                frame_path = os.path.join(output_dir, frame_filename)
                cv2.imwrite(frame_path, frame)
                extracted_count += 1
                
                # 每5帧打印一次进度
                if (i + 1) % 5 == 0 or (i + 1) == len(frame_indices):
                    print(f"✅ 已抽取 {i + 1}/{len(frame_indices)} 帧")
            else:
                print(f"⚠️  无法读取第 {frame_idx} 帧")
        
        cap.release()
        print(f"🎉 成功抽取 {extracted_count} 帧到 {output_dir}")
        return True
        
    except Exception as e:
        print(f"❌ 处理视频时出错: {e}")
        return False


def process_video_folder(video_folder, output_dir, num_frames=30):
    """
    处理文件夹中的所有视频文件
    
    Args:
        video_folder (str): 视频文件夹路径
        output_dir (str): 输出目录
        num_frames (int): 每个视频要抽取的帧数
    """
    # 支持的视频格式
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv', '*.webm']
    
    # 查找所有视频文件
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(video_folder, ext)))
        video_files.extend(glob.glob(os.path.join(video_folder, ext.upper())))
    
    if not video_files:
        print(f"❌ 在 {video_folder} 中未找到视频文件")
        return
    
    print(f"📁 找到 {len(video_files)} 个视频文件")
    
    # 处理每个视频
    success_count = 0
    for video_path in video_files:
        print(f"\n🎬 处理视频: {os.path.basename(video_path)}")
        if extract_frames_from_video(video_path, output_dir, num_frames):
            success_count += 1
    
    print(f"\n🎊 处理完成! 成功处理 {success_count}/{len(video_files)} 个视频")


def main():
    parser = argparse.ArgumentParser(description='从视频中抽取帧')
    parser.add_argument('--video_path', required=True, 
                       help='视频文件路径或视频文件夹路径')
    parser.add_argument('--out_dir', required=True,
                       help='输出帧目录')
    parser.add_argument('--num_frames', type=int, default=30,
                       help='要抽取的帧数 (默认: 30)')
    
    args = parser.parse_args()
    
    # 检查输入路径
    if not os.path.exists(args.video_path):
        print(f"❌ 输入路径不存在: {args.video_path}")
        return
    
    # 判断是文件还是文件夹
    if os.path.isfile(args.video_path):
        # 单个视频文件
        print(f"🎬 处理单个视频文件: {args.video_path}")
        extract_frames_from_video(args.video_path, args.out_dir, args.num_frames)
    elif os.path.isdir(args.video_path):
        # 视频文件夹
        print(f"📁 处理视频文件夹: {args.video_path}")
        process_video_folder(args.video_path, args.out_dir, args.num_frames)
    else:
        print(f"❌ 无效的输入路径: {args.video_path}")


if __name__ == "__main__":
    main()
