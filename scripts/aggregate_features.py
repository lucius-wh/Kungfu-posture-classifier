#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征聚合脚本
将关键点数据聚合成固定维度的特征向量
"""

import numpy as np
import argparse
import os
import glob
import pandas as pd
from pathlib import Path


def aggregate_single_video(keypoints_array):
    """
    对单个视频的关键点数据进行特征聚合
    
    Args:
        keypoints_array (np.array): 关键点数组 (num_frames, 33, 3)
        
    Returns:
        np.array: 聚合后的特征向量 (99,) 或 (297,)
    """
    num_frames, num_landmarks, num_coords = keypoints_array.shape
    
    # 基础特征：计算均值
    mean_features = np.mean(keypoints_array, axis=0)  # (33, 3)
    
    # 扩展特征：计算标准差
    std_features = np.std(keypoints_array, axis=0)  # (33, 3)
    
    # 扩展特征：计算帧间差异（速度特征）
    if num_frames > 1:
        frame_diffs = np.diff(keypoints_array, axis=0)  # (num_frames-1, 33, 3)
        velocity_features = np.mean(np.abs(frame_diffs), axis=0)  # (33, 3)
    else:
        velocity_features = np.zeros_like(mean_features)
    
    # 组合所有特征
    # 基础特征 (99维) + 标准差特征 (99维) + 速度特征 (99维) = 297维
    all_features = np.concatenate([
        mean_features.flatten(),      # 99维
        std_features.flatten(),       # 99维  
        velocity_features.flatten()   # 99维
    ])
    
    return all_features


def normalize_keypoints(keypoints_array):
    """
    对关键点进行归一化处理，减少相机距离的影响
    
    Args:
        keypoints_array (np.array): 关键点数组 (num_frames, 33, 3)
        
    Returns:
        np.array: 归一化后的关键点数组
    """
    normalized_keypoints = keypoints_array.copy()
    
    for frame_idx in range(keypoints_array.shape[0]):
        frame_keypoints = keypoints_array[frame_idx]  # (33, 3)
        
        # 计算躯干长度（肩膀到髋部的距离）
        # 肩膀关键点索引: 11(左肩), 12(右肩)
        # 髋部关键点索引: 23(左髋), 24(右髋)
        left_shoulder = frame_keypoints[11]
        right_shoulder = frame_keypoints[12]
        left_hip = frame_keypoints[23]
        right_hip = frame_keypoints[24]
        
        # 计算肩膀中心点和髋部中心点
        shoulder_center = (left_shoulder + right_shoulder) / 2
        hip_center = (left_hip + right_hip) / 2
        
        # 计算躯干长度
        torso_length = np.linalg.norm(shoulder_center - hip_center)
        
        if torso_length > 0:
            # 以躯干长度为尺度进行归一化
            normalized_keypoints[frame_idx] = frame_keypoints / torso_length
    
    return normalized_keypoints


def process_single_file(input_npy, output_npy, normalize=True):
    """
    处理单个npy文件
    
    Args:
        input_npy (str): 输入npy文件路径
        output_npy (str): 输出npy文件路径
        normalize (bool): 是否进行归一化
    """
    try:
        # 加载关键点数据
        keypoints_array = np.load(input_npy)
        print(f"📊 输入数据形状: {keypoints_array.shape}")
        
        # 归一化处理
        if normalize:
            keypoints_array = normalize_keypoints(keypoints_array)
            print("🔧 已进行关键点归一化")
        
        # 聚合特征
        features = aggregate_single_video(keypoints_array)
        print(f"📈 特征向量形状: {features.shape}")
        print(f"📈 特征向量范数: {np.linalg.norm(features):.4f}")
        
        # 保存特征
        os.makedirs(os.path.dirname(output_npy), exist_ok=True)
        np.save(output_npy, features)
        print(f"💾 特征已保存到: {output_npy}")
        
        return True
        
    except Exception as e:
        print(f"❌ 处理文件时出错: {e}")
        return False


def process_batch_files(input_dir, output_dir, labels_csv=None, normalize=True):
    """
    批量处理npy文件
    
    Args:
        input_dir (str): 输入目录
        output_dir (str): 输出目录
        labels_csv (str): 标签CSV文件路径
        normalize (bool): 是否进行归一化
    """
    # 查找所有npy文件
    npy_files = glob.glob(os.path.join(input_dir, "*.npy"))
    
    if not npy_files:
        print(f"❌ 在 {input_dir} 中未找到npy文件")
        return False
    
    print(f"📁 找到 {len(npy_files)} 个npy文件")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 存储所有特征和标签
    all_features = []
    all_labels = []
    file_info = []
    
    # 处理每个文件
    for npy_file in npy_files:
        filename = os.path.basename(npy_file)
        print(f"\n🎬 处理文件: {filename}")
        
        # 从文件名推断标签（如果未提供CSV）
        if labels_csv is None:
            # 尝试从文件名推断标签
            if 'wingchun' in filename.lower() or '咏春' in filename:
                label = 'wingchun'
            elif 'taichi' in filename.lower() or '太极' in filename:
                label = 'taichi'
            elif 'baji' in filename.lower() or '八极' in filename:
                label = 'baji'
            else:
                label = 'unknown'
        else:
            # 从CSV文件读取标签
            try:
                df = pd.read_csv(labels_csv)
                # 假设CSV有filename和label列
                matching_rows = df[df['filename'] == filename]
                if not matching_rows.empty:
                    label = matching_rows.iloc[0]['label']
                else:
                    label = 'unknown'
            except Exception as e:
                print(f"⚠️  读取标签时出错: {e}")
                label = 'unknown'
        
        # 处理文件
        keypoints_array = np.load(npy_file)
        
        # 归一化处理
        if normalize:
            keypoints_array = normalize_keypoints(keypoints_array)
        
        # 聚合特征
        features = aggregate_single_video(keypoints_array)
        
        all_features.append(features)
        all_labels.append(label)
        file_info.append({
            'filename': filename,
            'label': label,
            'feature_norm': np.linalg.norm(features)
        })
        
        print(f"✅ 标签: {label}, 特征范数: {np.linalg.norm(features):.4f}")
    
    # 转换为numpy数组
    features_array = np.array(all_features)
    labels_array = np.array(all_labels)
    
    print(f"\n📊 批量处理结果:")
    print(f"   - 总文件数: {len(all_features)}")
    print(f"   - 特征维度: {features_array.shape}")
    print(f"   - 标签分布: {dict(zip(*np.unique(labels_array, return_counts=True)))}")
    
    # 保存所有特征
    features_output = os.path.join(output_dir, "features.npy")
    np.save(features_output, features_array)
    print(f"💾 所有特征已保存到: {features_output}")
    
    # 保存标签
    labels_output = os.path.join(output_dir, "labels.csv")
    labels_df = pd.DataFrame({
        'filename': [info['filename'] for info in file_info],
        'label': [info['label'] for info in file_info],
        'feature_norm': [info['feature_norm'] for info in file_info]
    })
    labels_df.to_csv(labels_output, index=False)
    print(f"💾 标签已保存到: {labels_output}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='聚合关键点特征')
    parser.add_argument('--in_npy', 
                       help='输入npy文件路径（single模式）')
    parser.add_argument('--in_dir',
                       help='输入目录路径（batch模式）')
    parser.add_argument('--out_npy',
                       help='输出npy文件路径（single模式）')
    parser.add_argument('--out_dir',
                       help='输出目录路径（batch模式）')
    parser.add_argument('--mode', choices=['single', 'batch'], required=True,
                       help='处理模式')
    parser.add_argument('--labels_csv',
                       help='标签CSV文件路径（batch模式）')
    parser.add_argument('--normalize', type=bool, default=True,
                       help='是否进行关键点归一化（默认: True）')
    
    args = parser.parse_args()
    
    if args.mode == 'single':
        if not args.in_npy or not args.out_npy:
            print("❌ single模式需要指定 --in_npy 和 --out_npy")
            return
        
        print(f"🎯 单文件模式")
        print(f"📥 输入文件: {args.in_npy}")
        print(f"📤 输出文件: {args.out_npy}")
        print(f"🔧 归一化: {args.normalize}")
        
        success = process_single_file(args.in_npy, args.out_npy, args.normalize)
        
    elif args.mode == 'batch':
        if not args.in_dir or not args.out_dir:
            print("❌ batch模式需要指定 --in_dir 和 --out_dir")
            return
        
        print(f"🎯 批量模式")
        print(f"📥 输入目录: {args.in_dir}")
        print(f"📤 输出目录: {args.out_dir}")
        print(f"🏷️  标签文件: {args.labels_csv}")
        print(f"🔧 归一化: {args.normalize}")
        
        success = process_batch_files(args.in_dir, args.out_dir, args.labels_csv, args.normalize)
    
    if success:
        print("🎉 特征聚合完成!")
    else:
        print("❌ 特征聚合失败!")
        exit(1)


if __name__ == "__main__":
    main()
