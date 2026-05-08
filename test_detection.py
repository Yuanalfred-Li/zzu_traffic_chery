#!/usr/bin/env python3
"""
测试脚本：对比 PyTorch 和 TensorRT 模型的检测结果
"""
import cv2
import numpy as np
from ultralytics import YOLO

# 车辆类别 ID
VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

def test_pytorch_model(image_path, model_path):
    """使用 PyTorch 模型测试"""
    print(f"\n=== PyTorch 模型测试 ===")
    model = YOLO(model_path)
    results = model(image_path, conf=0.3, iou=0.45, verbose=False)

    detections = []
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id in VEHICLE_CLASSES:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append({
                    'class': VEHICLE_CLASSES[cls_id],
                    'conf': conf,
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                })

    print(f"检测到 {len(detections)} 个车辆:")
    for det in detections:
        print(f"  {det['class']}: conf={det['conf']:.3f}, bbox={[int(x) for x in det['bbox']]}")

    return detections

if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("用法: python3 test_detection.py <图像路径>")
        sys.exit(1)

    image_path = sys.argv[1]
    model_path = '/home/chery/yuan_ws/models/yolov8n.pt'

    # 测试 PyTorch 模型
    pt_detections = test_pytorch_model(image_path, model_path)

    print(f"\n请运行 ROS2 节点测试 TensorRT 模型:")
    print(f"  ros2 launch smart_traffic_conduct smart_traffic.launch.py")
