# 基于视频姿态识别的功夫分类系统

## 项目简介

本项目实现了一个基于MediaPipe姿态识别和KNN分类的功夫分类系统，能够识别三种功夫类型：
- 咏春拳 (Wing Chun)
- 太极拳 (Tai Chi)  
- 八极拳 (Ba Ji)

## 系统架构

```
视频输入 → 抽帧 → 姿态提取 → 特征聚合 → KNN分类 → 预测结果
```

## 文件结构

```
Kungfu_classifier/
|
├──scripts
|   | extract_frames.py          # 视频抽帧脚本
|   ├── extract_keypoints.py       # 关键点提取脚本
|   ├── aggregate_features.py      # 特征聚合脚本
|   ├── train_knn.py              # KNN训练脚本
|   ├── predict_video.py          # 视频预测脚本
├── requirements.txt          # 依赖包列表
├── README.md                 # 项目说明
├── data/                     # 数据目录
│   ├── raw_videos/          # 原始视频
│   │   ├── wingchun/        # 咏春拳视频
│   │   ├── taichi/          # 太极拳视频
│   │   └── baji/            # 八极拳视频
│   ├── extracted_frames/     # 抽取的帧
│   ├── features/            # 特征文件
│── models/              # 训练好的模型
|── prediction_output/       # 预测结果可视化
|
└── samples                   #预测样本 

```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用流程

### 1. 数据准备

将功夫视频按类别放入对应目录：
- `data/raw_videos/wingchun/` - 咏春拳视频
- `data/raw_videos/taichi/` - 太极拳视频  
- `data/raw_videos/baji/` - 八极拳视频

### 2. 视频抽帧

```bash
# 处理单个视频
python extract_frames.py --video_path data/raw_videos/wingchun/video1.mp4 --out_dir data/extracted_frames/wingchun_1/ --num_frames 30

# 批量处理文件夹
python extract_frames.py --video_path data/raw_videos/wingchun/ --out_dir data/extracted_frames/wingchun/ --num_frames 30
```

### 3. 关键点提取

```bash
python extract_keypoints.py --frames_dir data/extracted_frames/wingchun_1/ --out_npy data/features/wingchun_1.npy --visualize True
```

### 4. 特征聚合

```bash
# 单文件模式
python aggregate_features.py --in_npy data/features/wingchun_1.npy --out_npy data/features/wingchun_1_feat.npy --mode single

# 批量模式
python aggregate_features.py --in_dir data/features/ --out_dir data/features/aggregated/ --mode batch
```

### 5. 训练模型

```bash
python train_knn.py --features_npy data/features/aggregated/features.npy --labels_csv data/features/aggregated/labels.csv --k_values 3,5,7,9 --out_model data/models/knn_model.pkl
```

### 6. 预测新视频

```bash
python predict_video.py --video_path new_video.mp4 --model_path data/models/knn_model.pkl --visualize True --output_dir prediction_output/
```

## 核心特性

### 视频处理
- 自动抽取30帧（可配置）
- 智能帧采样（均匀分布或重复补齐）
- 图像尺寸优化（640px宽度）

### 姿态识别
- MediaPipe 33个关键点检测
- 失败帧智能填充（上一帧或零向量）
- 关键点归一化（基于躯干长度）

### 特征工程
- 均值特征 (99维)
- 标准差特征 (99维)  
- 速度特征 (99维)
- 总计297维特征向量

### 分类器
- KNN分类器
- 交叉验证选择最佳K值
- 特征标准化
- 混淆矩阵可视化

## 参数说明

### extract_frames.py
- `--video_path`: 视频文件或文件夹路径
- `--out_dir`: 输出帧目录
- `--num_frames`: 抽取帧数（默认30）

### extract_keypoints.py  
- `--frames_dir`: 帧图像目录
- `--out_npy`: 输出npy文件路径
- `--visualize`: 是否保存可视化图像

### aggregate_features.py
- `--in_npy`: 输入npy文件（single模式）
- `--in_dir`: 输入目录（batch模式）
- `--out_npy`: 输出npy文件（single模式）
- `--out_dir`: 输出目录（batch模式）
- `--mode`: 处理模式（single/batch）
- `--normalize`: 是否归一化关键点

### train_knn.py
- `--features_npy`: 特征文件路径
- `--labels_csv`: 标签文件路径
- `--k_values`: 候选K值（逗号分隔）
- `--out_model`: 输出模型路径
- `--cv_folds`: 交叉验证折数

### predict_video.py
- `--video_path`: 输入视频路径
- `--model_path`: 模型文件路径
- `--visualize`: 是否生成可视化
- `--output_dir`: 可视化输出目录

## 性能优化建议

1. **图像尺寸**: 建议将视频帧调整为640px宽度以平衡速度和精度
2. **关键点检测**: 使用static_image_mode=True提高单帧检测稳定性
3. **特征扩展**: 除均值外还计算标准差和速度特征提高鲁棒性
4. **数据增强**: 可考虑添加数据增强技术提高模型泛化能力
5. **模型选择**: 可尝试其他分类器如SVM、Random Forest等

## 故障排除

### 常见问题

1. **MediaPipe检测失败**
   - 检查图像质量和光照条件
   - 调整min_detection_confidence参数
   - 确保人体在图像中完整可见

2. **特征维度不匹配**
   - 确保所有视频都抽取相同数量的帧
   - 检查关键点提取是否成功

3. **模型预测准确率低**
   - 增加训练数据量
   - 调整特征工程策略
   - 尝试不同的K值

## 扩展功能

- 支持更多功夫类别
- 实时视频流预测
- Web界面集成
- 移动端部署
- 模型集成学习

## 许可证

MIT License
