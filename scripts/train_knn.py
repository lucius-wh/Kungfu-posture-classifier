#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KNN分类器训练脚本
训练KNN分类器并保存模型
"""

import numpy as np
import pandas as pd
import argparse
import os
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns


def load_features_and_labels(features_npy, labels_csv):
    """
    加载特征和标签数据
    
    Args:
        features_npy (str): 特征文件路径
        labels_csv (str): 标签文件路径
        
    Returns:
        tuple: (features, labels)
    """
    # 加载特征
    features = np.load(features_npy)
    print(f"📊 特征数据形状: {features.shape}")
    
    # 加载标签
    labels_df = pd.read_csv(labels_csv)
    labels = labels_df['label'].values
    print(f"📊 标签数据形状: {labels.shape}")
    
    # 检查数据一致性
    if len(features) != len(labels):
        raise ValueError(f"特征数量({len(features)})与标签数量({len(labels)})不匹配")
    
    # 打印标签分布
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f"📈 标签分布:")
    for label, count in zip(unique_labels, counts):
        print(f"   - {label}: {count} 个样本")
    
    return features, labels


def find_best_k(features, labels, k_values, cv_folds=5):
    """
    通过交叉验证找到最佳K值
    
    Args:
        features: 特征数据
        labels: 标签数据
        k_values: K值列表
        cv_folds: 交叉验证折数
        
    Returns:
        int: 最佳K值
    """
    print(f"🔍 开始K值交叉验证...")
    print(f"📊 候选K值: {k_values}")
    print(f"📊 交叉验证折数: {cv_folds}")
    
    # 标准化特征
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # 交叉验证
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    k_scores = {}
    
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        scores = cross_val_score(knn, features_scaled, labels, cv=cv, scoring='accuracy')
        mean_score = scores.mean()
        std_score = scores.std()
        k_scores[k] = (mean_score, std_score)
        
        print(f"   K={k}: 准确率 = {mean_score:.4f} ± {std_score:.4f}")
    
    # 选择最佳K值
    best_k = max(k_scores.keys(), key=lambda k: k_scores[k][0])
    best_score = k_scores[best_k][0]
    
    print(f"🏆 最佳K值: {best_k} (准确率: {best_score:.4f})")
    
    return best_k, k_scores


def train_knn_model(features, labels, k, test_size=0.2):
    """
    训练KNN模型
    
    Args:
        features: 特征数据
        labels: 标签数据
        k: K值
        test_size: 测试集比例
        
    Returns:
        tuple: (model, scaler, test_features, test_labels)
    """
    from sklearn.model_selection import train_test_split
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    print(f"📊 训练集大小: {len(X_train)}")
    print(f"📊 测试集大小: {len(X_test)}")
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 训练KNN模型
    print(f"🚀 开始训练KNN模型 (K={k})...")
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    
    # 在训练集上评估
    train_pred = knn.predict(X_train_scaled)
    train_accuracy = accuracy_score(y_train, train_pred)
    print(f"📈 训练集准确率: {train_accuracy:.4f}")
    
    # 在测试集上评估
    test_pred = knn.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, test_pred)
    print(f"📈 测试集准确率: {test_accuracy:.4f}")
    
    # 打印分类报告
    print(f"\n📊 测试集分类报告:")
    print(classification_report(y_test, test_pred))
    
    # 打印混淆矩阵
    print(f"\n📊 混淆矩阵:")
    cm = confusion_matrix(y_test, test_pred)
    print(cm)
    
    return knn, scaler, X_test_scaled, y_test


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称
        save_path: 保存路径
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 混淆矩阵已保存到: {save_path}")
    
    plt.show()


def save_model(model, scaler, output_path):
    """
    保存训练好的模型和标准化器
    
    Args:
        model: 训练好的模型
        scaler: 标准化器
        output_path: 保存路径
    """
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 保存模型和标准化器
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_dim': scaler.n_features_in_,
        'classes': model.classes_
    }
    
    joblib.dump(model_data, output_path)
    print(f"💾 模型已保存到: {output_path}")
    
    # 打印模型信息
    print(f"📊 模型信息:")
    print(f"   - 特征维度: {model_data['feature_dim']}")
    print(f"   - 类别数量: {len(model_data['classes'])}")
    print(f"   - 类别列表: {list(model_data['classes'])}")


def main():
    parser = argparse.ArgumentParser(description='训练KNN分类器')
    parser.add_argument('--features_npy', required=True,
                       help='特征npy文件路径')
    parser.add_argument('--labels_csv', required=True,
                       help='标签CSV文件路径')
    parser.add_argument('--k_values', default='3,5,7,9',
                       help='候选K值，用逗号分隔 (默认: 3,5,7,9)')
    parser.add_argument('--out_model', default='models/knn_model.pkl',
                       help='输出模型路径 (默认: models/knn_model.pkl)')
    parser.add_argument('--cv_folds', type=int, default=5,
                       help='交叉验证折数 (默认: 5)')
    parser.add_argument('--plot_cm', type=bool, default=True,
                       help='是否绘制混淆矩阵 (默认: True)')
    
    args = parser.parse_args()
    
    # 解析K值
    k_values = [int(k.strip()) for k in args.k_values.split(',')]
    
    print(f"🎯 开始训练KNN分类器")
    print(f"📥 特征文件: {args.features_npy}")
    print(f"📥 标签文件: {args.labels_csv}")
    print(f"📤 模型输出: {args.out_model}")
    print(f"🔍 候选K值: {k_values}")
    
    try:
        # 加载数据
        print(f"\n📊 加载数据...")
        features, labels = load_features_and_labels(args.features_npy, args.labels_csv)
        
        # 寻找最佳K值
        print(f"\n🔍 寻找最佳K值...")
        best_k, k_scores = find_best_k(features, labels, k_values, args.cv_folds)
        
        # 训练模型
        print(f"\n🚀 训练最终模型...")
        model, scaler, X_test, y_test = train_knn_model(features, labels, best_k)
        
        # 绘制混淆矩阵
        if args.plot_cm:
            print(f"\n📊 绘制混淆矩阵...")
            class_names = model.classes_
            cm_path = os.path.join(os.path.dirname(args.out_model), 'confusion_matrix.png')
            plot_confusion_matrix(y_test, model.predict(X_test), class_names, cm_path)
        
        # 保存模型
        print(f"\n💾 保存模型...")
        save_model(model, scaler, args.out_model)
        
        print(f"\n🎉 训练完成!")
        print(f"🏆 最佳K值: {best_k}")
        print(f"💾 模型已保存到: {args.out_model}")
        
    except Exception as e:
        print(f"❌ 训练过程中出错: {e}")
        exit(1)


if __name__ == "__main__":
    main()
