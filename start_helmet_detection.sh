#!/bin/bash
# 一键启动头盔检测系统和违规警告系统

# 配置
WORKSPACE="/home/chery/yuan_ws"
CAMERA_TOPIC="/a031_camera_2/image_raw"

# 加载ROS环境
source ${WORKSPACE}/install/setup.bash

echo "========================================="
echo "  启动头盔检测与违规警告系统"
echo "========================================="
echo ""
echo "功能模块："
echo "  1. 头盔检测节点 (C++)"
echo "  2. 人脸识别与数据库匹配"
echo "  3. 违规警告节点 (Python) - 语音与动作"
echo ""
echo "警告阈值："
echo "  - 1次违规：首次警告"
echo "  - 2次违规：二次警告"
echo "  - 3次违规：三次警告"
echo ""
echo "========================================="
echo ""

# 启动头盔检测节点
echo "[启动] 头盔检测节点..."
ros2 run helmet_detection_cpp helmet_detection_node &
DETECTION_PID=$!
echo "[成功] 头盔检测节点 PID: ${DETECTION_PID}"

# 等待节点初始化
sleep 2

# 启动违规警告节点
echo "[启动] 违规警告节点..."
ros2 run helmet_detection_cpp violation_alert_node &
ALERT_PID=$!
echo "[成功] 违规警告节点 PID: ${ALERT_PID}"

echo ""
echo "========================================="
echo "  系统启动完成"
echo "========================================="
echo ""
echo "运行中的节点："
echo "  - PID ${DETECTION_PID}: helmet_detection_node"
echo "  - PID ${ALERT_PID}: violation_alert_node"
echo ""
echo "按 Ctrl+C 停止所有节点"
echo "========================================="
echo ""

# 等待任一进程退出
wait ${DETECTION_PID} ${ALERT_PID}