# Helmet Detection C++ - ROS2

基于 ROS2 Humble 的 C++ 电动车头盔违规检测系统

## 概述

这是一个使用 TensorRT 加速的高性能头盔检测系统，用于检测电动自行车驾驶员和乘客是否正确佩戴头盔。

## 系统要求

- ROS2 Humble
- TensorRT 8.6+
- CUDA 11.4+
- OpenCV 4.x
- CMake 3.8+

## 项目结构
```
helmet_detection_cpp/
├── include/
│   ├── helmet_detection_node.hpp  # 主节点头文件
│   ├── trt_infer.hpp           # TensorRT 推理头文件
│   ├── face_infer.hpp          # 人脸推理头文件
│   ├── iou_utils.hpp           # IoU 工具类
│   └── tracker.hpp            # 目标跟踪器
├── src/
│   ├── helmet_detection_node.cpp # 主节点实现
│   ├── trt_infer.cpp          # TensorRT 推理实现
│   ├── face_infer.cpp          # 人脸推理实现
│   ├── iou_utils.cpp          # IoU 工具实现
│   ├── tracker.cpp             # 跟踪器实现
│   ├── violation_alert_node.py # 违规警告节点（Python）
│   └── main.cpp              # 程序入口
├── CMakeLists.txt             # CMake 构建文件
├── package.xml                # ROS2 包描述文件
├── user_photos/              # 违规人员照片存储目录（自动创建）
├── face_db.db               # 人脸特征数据库（自动创建）
├── LOGGING.md                # 日志输出说明文档
└── launch/
    └── helmet_detection.launch.py # 启动文件
```

## 模型

### YOLO 头盔检测模型

- **输入尺寸**: 640x640
- **输出类别**:
  - 0: helmet (佩戴头盔)
  - 1: no_helmet (未佩戴头盔)
  - 2: two_wheel (电动车)

### 人脸识别模型

- **模型**: VGG Face (已转换为TensorRT格式)
- **输入尺寸**: 160x160
- **功能**:
  - 提取人脸特征向量
  - 与数据库中已知人脸匹配
  - 新用户自动注册
  - 违规人员照片存储
- **数据库**: SQLite3存储人脸特征和用户信息
- **存储目录**: `user_photos/`存储违规人员的照片

## 编译

```bash
cd /home/chery/yuan_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select helmet_detection_cpp --cmake-args -DCMAKE_BUILD_TYPE=Release
```

## 运行

### 方式1：使用一键启动脚本（推荐）

```bash
# 直接运行启动脚本
/home/chery/yuan_ws/start_helmet_detection.sh
```

**启动脚本功能**：
- 自动加载ROS环境
- 启动头盔检测节点（C++）
- 启动违规警告节点（Python）
- 显示运行状态和进程ID
- Ctrl+C一键停止所有节点

### 方式2：使用 launch 文件

```bash
# 编译完成后，source 工作空间
source /home/chery/yuan_ws/install/setup.bash

# 运行头盔检测节点
ros2 run helmet_detection_cpp helmet_detection_node
```

```bash
# 在另一个终端source 工作空间
source /home/chery/yuan_ws/install/setup.bash

# 在另一个终端运行违规警告节点
ros2 run helmet_detection_cpp violation_alert_node.py
```

### 方式3：使用 launch 文件运行

```bash
source install/setup.bash
ros2 launch helmet_detection_cpp helmet_detection.launch.py
```

### 运行违规警告节点

违规警告节点会自动监控违规计数并触发语音和动作警告：

```bash
source install/setup.bash
ros2 run helmet_detection_cpp violation_alert_node.py
```

## 参数

| 参数名 | 默认值 | 说明 |
|--------|---------|------|
| image_topic | /a031_camera_2/image_raw | 输入图像话题 |
| helmet_model_path | /home/chery/yuan_ws/models/helmet.trt | TensorRT 模型路径 |
| face_model_path | /home/chery/yuan_ws/models/vgg_face.trt | 人脸识别TensorRT模型路径 |
| user_photo_dir | /home/chery/yuan_ws/src/helmet_detection_cpp/user_photos | 用户照片存储目录 |
| conf_threshold | 0.45 | 置信度阈值 |
| nms_threshold | 0.45 | NMS 阈值 |
| distance_threshold | 120.0 | 骑手到车辆的距离阈值 |
| frame_skip | 4 | 跳帧数（性能优化） |
| publish_image | true | 是否发布检测结果图像 |

## 输出话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /violation_result | std_msgs::msg::String | 违规检测结果，格式：`violation:true/false;count` |
| /violation_image | sensor_msgs::msg::Image | 带标注的检测结果图像 |
| /violation_face_counter | std_msgs::msg::String | 当前帧违规人员计数，格式：`User_N:count, User_M:count` |

### 输出格式示例

**/violation_result**:
```
violation:2
violation:0
```

**/violation_face_counter**:
```
User_1:5, User_2:3, User_3:1
No violations in current frame
```

## 性能特性

- ✅ TensorRT 加速推理
- ✅ 异步推理（enqueueV2）
- ✅ 多线程架构（ROS 回调线程 + 推理线程）
- ✅ 手动 CUDA 内存管理
- ✅ 目标跟踪（避免重复计数）
- ✅ IoU 匹配算法

## 主要功能

1. **YOLO 物体检测**
   - 检测头盔、无头盔人员和电动车
   - TensorRT 加速推理

2. **违规判断**
   - 基于 IoU 匹配判断是否为骑手
   - 仅对骑手中的无头盔人员标记为违规

3. **人脸识别与记录** (新增功能)
   - 对违规人员进行人脸检测
   - 提取人脸特征并与数据库匹配
   - 新用户自动注册为User_N
   - 存储违规人员的人脸照片到user_photos目录
   - 更新用户违规次数统计
   - 5秒冷却期避免重复计数

4. **目标跟踪**
   - 使用 IoU 跟踪器
   - 每个违规人员只计一次

5. **结果发布**
   - 简化的违规状态输出（violation:true/false;count）
   - 带标注的检测图像
   - 当前帧违规人员及次数输出（User_N:count格式）

6. **违规警告系统** (violation_alert_node)
   - 订阅 /violation_face_counter 话题
   - 监控每个用户的违规次数
   - 当违规次数达到阈值时触发语音和动作警告：
     - 1次：首次警告 - "为了您的安全，请佩戴安全头盔"
     - 2次：第二次警告 - "您已违规两次，下次将进行安全教育"
     - 3次：第三次警告 - "您近期已有三次违规行为，请靠边停车接受安全教育"
   - **全局防抖动机制**：一次播报完成后3秒内不会再触发新的播报
   - 通过HTTP请求控制TTS语音播放和机械臂动作

### 违规警告系统详细说明

#### 工作原理

1. **头盔检测节点**（helmet_detection_node）：
   - 检测违规人员
   - 进行人脸识别和数据库匹配
   - 发布 `/violation_face_counter` 话题，格式：`User_1:5, User_2:3`

2. **违规警告节点**（violation_alert_node）：
   - 订阅 `/violation_face_counter` 话题
   - 解析每个用户的违规次数
   - 根据违规次数阈值触发相应的警告
   - **全局防抖动**：确保一次播报完成后的3秒内不会触发新的播报

#### 防抖动机制

**问题场景**：
```
时间轴：
0秒    -> 检测到 User_1:1，触发播报
1秒    -> 检测到 User_2:1，忽略（在上次播报的3秒冷却期内）
2秒    -> 检测到 User_3:1，忽略（在上次播报的3秒冷却期内）
3秒    -> 冷却期结束，可以接受新的播报触发
```

**实现方式**：
- 记录每次播报的时间戳
- 每次触发前检查距离上次播报是否超过3秒
- 使用线程锁防止并发触发
- 在冷却期内显示防抖动日志

#### 警告级别

| 违规次数 | 循环等级 | 语音提示 | 动作 | 说明 |
|---------|---------|---------|------|------|
| 1次 | 1 | "为了您的安全，请佩戴安全头盔" | Traffic_Stop | 首次警告 |
| 2次 | 2 | "您已违规两次，下次将进行安全教育" | Traffic_Stop | 第二次警告 |
| 3次 | 3 | "您近期已有三次违规行为，请靠边停车接受安全教育" | Traffic_Stop | 第三次警告 |
| 4次 | 4 | "您近期已多次未佩戴头盔，请注意安全" | Traffic_Stop | 多次警告 |
| 5次 | 5 | "您近期已多次未佩戴头盔，请注意安全" | Traffic_Stop | 多次警告 |
| 6次 | 1 | "为了您的安全，请佩戴安全头盔" | Traffic_Stop | 循环开始 |
| 7次 | 2 | "您已违规两次，下次将进行安全教育" | Traffic_Stop | 循环继续 |
| ... | ... | ... | ... | 每5次一循环 |

**循环机制**：
- 每5次违规为一个循环周期
- 循环等级计算：`违规次数 % 5`（结果为0时使用5）
- 第6次违规时（6%5=1），回到循环等级1的提示
- 第7次违规时（7%5=2），使用循环等级2的提示
- 以此类推

#### 触发机制

- 每个用户独立计数和触发
- 当违规次数达到新的循环等级时触发警告
- 同一循环等级不会重复触发（例如：1次和6次虽然都是循环等级1，但在不同周期，都会触发）
- **全局防抖动：一次播报完成后的5秒内不会触发新的播报**
- 通过HTTP请求控制TTS语音和机械臂动作

#### API配置

默认API地址（可在 `src/violation_alert_node.py` 中修改）：
- TTS语音: `http://192.168.11.1:8888/mgcs/tts/play_tts`
- 机械臂动作: `http://192.168.11.1:8888/mgcs/motion/arm_motion_start`

## 验收标准完成情况

- ✅ 正确识别头盔与电动车
- ✅ 仅违规目标做人脸检测
- ✅ 人脸特征存储与匹配
- ✅ 违规人员照片存储
- ✅ FPS 稳定（使用 TensorRT 加速）
- ✅ CPU 占用显著降低（C++ 实现）
- ⏳  稳定运行 10 分钟（需要实际测试）

## 注意事项

1. 模型文件必须预先放置在指定路径：
   - `/home/chery/yuan_ws/models/helmet.trt`
   - `/home/chery/yuan_ws/models/vgg_face.trt`

2. 确保摄像头话题 `/a031_camera_2/image_raw` 正常发布

3. 人脸检测功能已启用：
   - 首次检测到违规人员时会自动注册为新用户（User_N）
   - 人脸照片保存在 `user_photos/` 目录下
   - 人脸特征存储在 `face_db.db` 数据库中
   - 已注册用户再次违规时会更新计数（有5秒冷却期）

4. 数据库和照片目录会在首次运行时自动创建

5. 违规警告系统配置：
   - 确保 TTS 和机械臂 API 服务正常工作（http://192.168.11.1:8888）
   - 可在 `src/violation_alert_node.py` 中修改API地址和警告内容
   - 默认警告阈值：3次、5次、10次违规

6. 日志输出已简化：
   - 仅显示关键信息：新用户、计数更新、冷却期状态
   - 详细的调试信息已注释（原始输出、预处理详情等）
   - 如需查看详细日志，参考 `LOGGING.md` 文件


## 相关文档

- [日志输出说明](LOGGING.md) - 详细的日志格式和配置说明

## 维护者

zhengzhou university,yuan li <1922184821@qq.com >