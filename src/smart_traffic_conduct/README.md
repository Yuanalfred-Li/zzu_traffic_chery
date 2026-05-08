# Smart Traffic Conduct

智能交通信号灯控制系统，基于 YOLOv8 和 TensorRT 的实时车辆检测和交通流量优化。

## 功能特性

- **实时车辆检测**: 使用 YOLOv8n 模型进行高精度的车辆检测
- **车辆追踪**: 基于追踪算法实现车辆跟踪
- **动态信号灯控制**: 根据实时车辆流量自动调整信号灯时长
- **TensorRT 加速**: 使用 TensorRT 进行高性能推理
- **ROS2 集成**: 完整的 ROS2 节点实现

## 系统架构

### 车辆类别
使用 COCO 数据集的车辆类别：
- Car (ID: 2)
- Motorcycle (ID: 3)
- Bus (ID: 5)
- Truck (ID: 7)

### 信号灯参数
- 最小绿灯时长: 15秒
- 最大绿灯时长: 60秒
- 黄灯时长: 3秒
- 红灯时长: 15秒
- 车辆数阈值: 低流量=8辆，高流量=40辆

## 依赖项

- ROS2 Humble (或兼容版本)
- OpenCV
- TensorRT 8.6
- CUDA 11.x
- cv_bridge

## 安装说明

### 1. 模型准备

模型文件已经准备好在 `/home/chery/yuan_ws/models/`:
- `smart_traffic.onnx` - ONNX 格式模型
- `smart_traffic.trt` - TensorRT 引擎

### 2. 编译包

```bash
cd /home/chery/yuan_ws
colcon build --packages-select smart_traffic_conduct --symlink-install
source install/setup.bash
```

### 3. 运行节点

```bash
ros2 launch smart_traffic_conduct smart_traffic.launch.py
```

## ROS2 话题

### 订阅话题
- `/a031_camera_1/image_raw` - 输入图像话题（可通过参数修改）

### 发布话题
- `/smart_traffic_result` - 交通信号灯控制结果（文本格式）
- `/smart_traffic_image_result` - 带标注的检测结果图像

## 参数配置

可以在 launch 文件中配置以下参数：

- `engine_path`: TensorRT 引擎文件路径（默认：`/home/chery/yuan_ws/models/smart_traffic.trt`）
- `camera_topic`: 相机图像话题（默认：`/a031_camera_1/image_raw`）
- `result_topic`: 结果文本话题（默认：`/smart_traffic_result`）
- `image_result_topic`: 结果图像话题（默认：`/smart_traffic_image_result`）
- `conf_threshold`: 置信度阈值（默认：0.3）
- `iou_threshold`: NMS IoU 阈值（默认：0.45）
- `input_width`: 模型输入宽度（默认：640）
- `input_height`: 模型输入高度（默认：640）
- `line_y`: 车辆计数线Y坐标（默认：200）

## 交通信号灯控制逻辑

系统根据实时车辆数量动态调整绿灯时长：

1. **检测阶段**: 使用 YOLOv8 检测车辆，追踪器跟踪车辆轨迹
2. **计数阶段**: 当车辆穿越检测线时进行计数
3. **决策阶段**: 根据当前车辆数量计算下一个绿灯周期时长
4. **执行阶段**: 执行信号灯状态转换（绿灯 -> 黄灯 -> 红灯 -> 绿灯）

绿灯时长计算公式：
```python
if car_count <= 8:
    green_time = 15秒
elif car_count >= 40:
    green_time = 60秒
else:
    green_time = 15 + (car_count - 8) / (40 - 8) * (60 - 15)
```

## 模型转换

如果需要重新生成模型，可以使用以下步骤：

### 1. 导出 ONNX
```bash
cd /home/chery/yuan_ws/models
python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', simplify=True, imgsz=640, opset=12, half=False)
"
```

### 2. 转换为 TensorRT
```bash
/usr/src/tensorrt/bin/trtexec \n  --onnx=/home/chery/yuan_ws/models/smart_traffic.onnx \n  --saveEngine=/home/chery/yuan_ws/models/smart_traffic.trt \n  --memPoolSize=workspace:1024 \n  --fp16
```

## 性能指标

- 检测速度: 约 247 FPS（基于 TensorRT，FP16 精度）
- 推理延迟: 约 4.5ms 平均延迟
- 跟踪准确率: 高，基于 IoU 匹配

## 开发说明

### 项目结构
```
smart_traffic_conduct/
├── include/smart_traffic_conduct/
│   ├── iou_utils.hpp           # IoU 计算和 NMS
│   ├── trt_infer.hpp           # TensorRT 推理器
│   ├── tracker.hpp              # 车辆追踪器
│   ├── traffic_controller.hpp   # 信号灯控制器
│   ├── trt_image_preprocess.hpp # 图像预处理（仿射变换）
│   └── smart_traffic_node.hpp   # ROS2 节点
├── src/
│   ├── iou_utils.cpp
│   ├── trt_infer.cpp
│   ├── tracker.cpp
│   ├── traffic_controller.cpp
│   ├── smart_traffic_node.cpp
│   ├── keep_ratio_resize.cu    # CUDA 预处理内核
│   └── main.cpp                # 主程序入口
├── launch/
│   └── smart_traffic.launch.py  # 启动文件
├── CMakeLists.txt
├── package.xml
└── README.md
```

### 技术栈
- **推理引擎**: TensorRT 8.6
- **深度学习**: YOLOv8n
- **追踪算法**: 基于IoU的贪心匹配算法
- **图像处理**: OpenCV + CUDA
- **中间件**: ROS2 Humble

## 故障排除

### 编译错误
- 确保已正确安装 TensorRT 和 CUDA
- 检查 CMakeLists.txt 中的路径设置
- 确认 Python 环境中有 cv_bridge

### 运行时错误
- 检查引擎文件路径是否正确
- 确认相机话题正在发布
- 验证 CUDA 设备可用：`nvidia-smi`

### 性能问题
- 确认使用 FP16 精度
- 检查 GPU 使用率：`nvidia-smi`
- 调整输入分辨率以平衡精度和速度

## 许可证

Apache 2.0

## 致谢

- 基于原始 Signal-Sense-main Python 项目重构
- 使用 helmet_detection_cpp 的 TensorRT 框架作为基础
- YOLOv8 由 Ultralytics 开发