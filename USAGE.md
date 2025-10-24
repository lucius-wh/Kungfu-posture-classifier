# 功夫分类系统使用指南

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 快速测试
```bash
python quick_test.py
```

### 3. 完整演示
```bash
python demo_pipeline.py
```

## 详细使用步骤

### 步骤1: 准备数据

将功夫视频按类别放入对应目录：
```
data/raw_videos/
├── wingchun/     # 咏春拳视频
├── taichi/       # 太极拳视频
└── baji/         # 八极拳视频
```

### 步骤2: 视频抽帧

```bash
# 处理单个视频
python extract_frames.py --video_path data/raw_videos/wingchun/video1.mp4 --out_dir data/extracted_frames/wingchun_1/ --num_frames 30

# 批量处理文件夹
python extract_frames.py --video_path data/raw_videos/wingchun/ --out_dir data/extracted_frames/wingchun/ --num_frames 30
```

### 步骤3: 关键点提取

```bash
python extract_keypoints.py --frames_dir data/extracted_frames/wingchun_1/ --out_npy data/features/wingchun_1.npy --visualize True
```

### 步骤4: 特征聚合

```bash
# 单文件模式
python aggregate_features.py --in_npy data/features/wingchun_1.npy --out_npy data/features/wingchun_1_feat.npy --mode single

# 批量模式
python aggregate_features.py --in_dir data/features/ --out_dir data/features/aggregated/ --mode batch
```

### 步骤5: 训练模型

```bash
python train_knn.py --features_npy data/features/aggregated/features.npy --labels_csv data/features/aggregated/labels.csv --k_values 3,5,7,9 --out_model data/models/knn_model.pkl
```

### 步骤6: 预测新视频

```bash
python predict_video.py --video_path new_video.mp4 --model_path data/models/knn_model.pkl --visualize True --output_dir prediction_output/
```

## 参数详解

### extract_frames.py 参数
- `--video_path`: 视频文件或文件夹路径
- `--out_dir`: 输出帧目录
- `--num_frames`: 抽取帧数（默认30）

### extract_keypoints.py 参数
- `--frames_dir`: 帧图像目录
- `--out_npy`: 输出npy文件路径
- `--visualize`: 是否保存可视化图像

### aggregate_features.py 参数
- `--in_npy`: 输入npy文件（single模式）
- `--in_dir`: 输入目录（batch模式）
- `--out_npy`: 输出npy文件（single模式）
- `--out_dir`: 输出目录（batch模式）
- `--mode`: 处理模式（single/batch）
- `--normalize`: 是否归一化关键点

### train_knn.py 参数
- `--features_npy`: 特征文件路径
- `--labels_csv`: 标签文件路径
- `--k_values`: 候选K值（逗号分隔）
- `--out_model`: 输出模型路径
- `--cv_folds`: 交叉验证折数

### predict_video.py 参数
- `--video_path`: 输入视频路径
- `--model_path`: 模型文件路径
- `--visualize`: 是否生成可视化
- `--output_dir`: 可视化输出目录

## 常见问题

### Q: MediaPipe检测失败怎么办？
A: 
1. 确保人体在图像中完整可见
2. 检查图像质量和光照条件
3. 调整min_detection_confidence参数

### Q: 特征维度不匹配怎么办？
A: 
1. 确保所有视频都抽取相同数量的帧
2. 检查关键点提取是否成功
3. 验证特征聚合参数设置

### Q: 模型预测准确率低怎么办？
A: 
1. 增加训练数据量
2. 调整特征工程策略
3. 尝试不同的K值
4. 检查数据质量

### Q: 如何提高系统性能？
A: 
1. 调整图像尺寸（建议640px宽度）
2. 使用GPU加速（如果可用）
3. 优化特征提取参数
4. 考虑模型集成

## 扩展功能

### 添加新的功夫类别
1. 在`data/raw_videos/`下创建新类别目录
2. 添加对应的标签到`labels.csv`
3. 重新训练模型

### 实时视频流预测
可以修改`predict_video.py`支持摄像头输入：
```python
cap = cv2.VideoCapture(0)  # 使用摄像头
```

### Web界面集成
可以创建Flask或Streamlit应用来提供Web界面。

## 性能优化建议

1. **图像预处理**: 调整图像尺寸以平衡速度和精度
2. **特征工程**: 尝试不同的特征组合
3. **模型选择**: 比较不同分类器的性能
4. **数据增强**: 使用数据增强技术提高泛化能力
5. **集成学习**: 使用多个模型的集成预测

## 故障排除

### 依赖问题
```bash
# 重新安装依赖
pip install --upgrade -r requirements.txt
```

### 内存不足
- 减少batch_size
- 降低图像分辨率
- 使用更少的特征维度

### 检测失败
- 检查视频质量
- 调整检测参数
- 使用更好的光照条件

## 技术支持

如果遇到问题，请检查：
1. Python版本（需要3.7+）
2. 依赖包版本
3. 文件路径和权限
4. 数据格式和大小

## 更新日志

- v1.0: 初始版本，支持三种功夫分类
- 支持视频抽帧、关键点提取、特征聚合、模型训练和预测
- 包含完整的演示和测试脚本
