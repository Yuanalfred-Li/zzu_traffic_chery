# 日志输出说明

## 简化后的日志输出

### 启动时日志

```
[INFO] [timestamp] [helmet_detection_node]: Parameters: conf=0.25, distance=120.0, skip=4
[INFO] [timestamp] [helmet_detection_node]: Loading helmet engine from: /home/chery/yuan_ws/models/helmet.trt
Engine loaded successfully from: /home/chery/yuan_ws/models/helmet.trt
[INFO] [timestamp] [helmet_detection_node]: Loading face engine from: /home/chery/yuan_ws/models/vgg_face.trt
Face engine loaded: /home/chery/yuan_ws/models/vgg_face.trt
[INFO] [timestamp] [helmet_detection_node]: Database initialized: /home/chery/yuan_ws/src/helmet_detection_cpp/face_db.db
[INFO] [timestamp] [helmet_detection_node]: Face detection enabled with database: /home/chery/yuan_ws/src/helmet_detection_cpp/face_db.db
[INFO] [timestamp] [helmet_detection_node]: User photos directory: /home/chery/yuan_ws/src/helmet_detection_cpp/user_photos
[INFO] [timestamp] [helmet_detection_node]: Subscribed to: /a031_camera_2/image_raw
[INFO] [timestamp] [helmet_detection_node]: Publishing to: /violation_result, /violation_image, /violation_face_counter
[INFO] [timestamp] [helmet_detection_node]: Helmet Detection Node initialized successfully
```

### 运行时日志

#### 1. 检测到新违规用户（保存照片）
```
[INFO] [timestamp] [helmet_detection_node]: [NEW] User_3 | Count: 1 | Saved: /home/chery/yuan_ws/src/helmet_detection_cpp/user_photos/User_3_1777428127.jpg
```

#### 2. 检测到已存在的用户（更新计数）
```
[INFO] [timestamp] [helmet_detection_node]: [UPDATE] User_1 | Count: 5
```

#### 3. 用户在冷却期内（不更新计数）
```
[INFO] [timestamp] [helmet_detection_node]: [COOLDOWN] User_1 | Count: 5 (not updated)
```

#### 4. 无违规情况
终端不会显示日志（静默运行）

### 已移除的调试信息

以下调试日志已被注释掉，不再显示：

1. ❌ 原始模型输出详情
   - ~~Raw model output (first 3 detections)~~
   - ~~Raw 0: cx=..., cy=..., w=..., h=..., conf=..., cls=...~~

2. ❌ 检测到的所有框信息
   - ~~Detected X boxes~~
   - ~~Box 0: class=..., conf=..., coords=[...]~~

3. ❌ 预处理信息
   - ~~Preprocess: orig=640x480, target=640x640, ...~~

4. ❌ 仿射变换矩阵
   - ~~Affine matrix - forward: [...]~~
   - ~~Affine matrix - reverse: [...]~~

5. ❌ CUDA buffer分配信息
   - ~~Allocated CUDA buffers: input=..., output=...~~

### 剩余的重要日志

仅保留关键信息：
- ✅ 节点初始化状态
- ✅ 模型加载情况
- ✅ 新用户检测（含照片保存路径）
- ✅ 用户计数更新
- ✅ 冷却期状态

### 违规警告节点日志

```
[INFO] [timestamp] [violation_alert_node]: Violation Alert Node initialized
[INFO] [timestamp] [violation_alert_node]: Subscribed to /violation_face_counter
[INFO] [timestamp] [violation_alert_node]: Alert thresholds: [1, 2, 3]
[INFO] [timestamp] [violation_alert_node]: Received violation data: User_1:2, User_2:1
[INFO] [timestamp] [violation_alert_node]: [触发警告] User_1 违规 2 次 - 第二次警告（2次违规）
[INFO] [timestamp] [violation_alert_node]: 执行警告 - User_1: 第二次警告（2次违规）
[INFO] [timestamp] [violation_alert_node]: TTS request status: 200
[INFO] [timestamp] [violation_alert_node]: Arm motion request status: 200
```

## 使用说明

### 启动节点（查看日志）

```bash
cd /home/chery/yuan_ws
source install/setup.bash
ros2 run helmet_detection_cpp helmet_detection_node
```

### 使用一键启动脚本

```bash
/home/chery/yuan_ws/start_helmet_detection.sh
```

### 查看特定话题（替代日志）

如果想实时查看检测结果，可以订阅话题：

```bash
# 查看违规状态
ros2 topic echo /violation_result

# 查看违规人员计数
ros2 topic echo /violation_face_counter
```

## 日志级别调整

如需恢复调试日志，可以修改以下文件：

1. `src/helmet_detection_node.cpp` - 取消注释第244-248行
2. `src/trt_infer.cpp` - 取消注释第146-154行和第118-119行
3. `src/trt_infer.cpp` - 取消注释第232-237行（原始输出）

然后重新编译：
```bash
colcon build --packages-select helmet_detection_cpp
```