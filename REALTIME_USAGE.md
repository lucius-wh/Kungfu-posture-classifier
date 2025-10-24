# 实时视频预测使用说明

## 功能特性

实时视频预测系统提供以下功能：

### 🎯 实时预测
- 实时检测人体关键点
- 基于关键点序列进行功夫分类
- 动态显示预测结果和置信度

### 🎨 可视化功能
- **关键点显示**: 实时绘制33个人体关键点
- **中文文本**: 支持中文预测结果和置信度显示
- **性能监控**: 显示实时FPS和缓冲区状态
- **预测历史**: 显示最近几次预测结果

### 🎮 交互控制
- **'q' 键**: 退出程序
- **'s' 键**: 保存当前帧快照
- **'r' 键**: 重置预测缓冲区

## 使用方法

### 基本用法

```bash
python3 realtime_predict.py --video_path sample01.mp4 --model_path data/models/knn_model.pkl
```

### 完整参数

```bash
python3 realtime_predict.py \
    --video_path sample01.mp4 \
    --model_path data/models/knn_model.pkl \
    --output_path output_video.mp4 \
    --buffer_size 30
```

### 参数说明

- `--video_path`: 输入视频路径（必需）
- `--model_path`: 训练好的模型路径（默认: data/models/knn_model.pkl）
- `--output_path`: 输出视频路径（可选，用于保存处理后的视频）
- `--buffer_size`: 关键点缓冲区大小（默认: 30帧）

## 工作原理

### 1. 关键点提取
- 使用MediaPipe实时检测人体33个关键点
- 对关键点进行归一化处理
- 维护一个滑动窗口缓冲区

### 2. 特征聚合
- 计算关键点的均值特征
- 计算关键点的标准差特征
- 计算关键点的速度特征
- 组合成297维特征向量

### 3. 实时预测
- 当缓冲区达到最小帧数（5帧）时开始预测
- 使用KNN分类器进行预测
- 显示预测结果和置信度

### 4. 可视化渲染
- 使用PIL绘制中文文本
- 实时显示关键点
- 显示性能统计信息

## 性能优化

### 缓冲区设置
- **小缓冲区 (10-15帧)**: 响应更快，但可能不够稳定
- **中等缓冲区 (20-30帧)**: 平衡响应速度和稳定性
- **大缓冲区 (40-50帧)**: 更稳定，但响应较慢

### 系统要求
- **CPU**: 建议4核以上
- **内存**: 建议8GB以上
- **GPU**: 可选，用于加速MediaPipe处理

## 故障排除

### 常见问题

1. **中文文本显示为方框**
   - 确保系统安装了中文字体
   - 检查PIL库是否正确安装

2. **预测结果不稳定**
   - 增加缓冲区大小
   - 确保视频中人体完整可见
   - 检查光照条件

3. **处理速度慢**
   - 降低视频分辨率
   - 减少缓冲区大小
   - 使用GPU加速（如果可用）

4. **关键点检测失败**
   - 确保人体在视频中完整可见
   - 检查视频质量和光照
   - 调整MediaPipe检测参数

### 调试技巧

1. **查看缓冲区状态**: 观察"缓冲区: X/30"显示
2. **检查预测历史**: 观察"最近预测"显示
3. **监控FPS**: 确保处理速度满足实时要求
4. **保存快照**: 使用's'键保存问题帧进行分析

## 扩展功能

### 自定义显示
可以修改 `draw_chinese_text` 函数来自定义显示内容：

```python
# 添加更多信息显示
draw.text((10, 130), "自定义信息", fill=(255, 255, 255), font=self.font_small)
```

### 预测阈值
可以设置置信度阈值来过滤低质量预测：

```python
if result['confidence'] > 0.7:  # 只显示高置信度预测
    self.current_prediction = result['prediction']
```

### 多类别显示
可以显示所有类别的概率：

```python
for i, (class_name, prob) in enumerate(result['probabilities'].items()):
    text = f"{class_name}: {prob:.3f}"
    draw.text((10, 150 + i*20), text, fill=(255, 255, 255), font=self.font_small)
```

## 示例命令

```bash
# 基本实时预测
python3 realtime_predict.py --video_path sample01.mp4

# 保存输出视频
python3 realtime_predict.py --video_path sample01.mp4 --output_path result.mp4

# 调整缓冲区大小
python3 realtime_predict.py --video_path sample01.mp4 --buffer_size 20

# 使用自定义模型
python3 realtime_predict.py --video_path sample01.mp4 --model_path my_model.pkl
```

## 注意事项

1. **首次运行**: 需要安装所有依赖包
2. **视频格式**: 支持常见视频格式（MP4, AVI, MOV等）
3. **系统兼容**: 在macOS上测试，其他系统可能需要调整字体路径
4. **性能**: 实时处理对系统性能有一定要求
5. **准确性**: 预测准确性取决于训练数据的质量和数量
