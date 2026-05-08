from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import ExecuteProcess
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    return LaunchDescription([
        # 头盔检测主节点
        Node(
            package='helmet_detection_cpp',
            executable='helmet_detection_node',
            name='helmet_detection_node',
            output='screen',
            parameters=[{
                'image_topic': '/a031_camera_2/image_raw',
                'helmet_model_path': '/home/chery/yuan_ws/models/helmet.trt',
                'face_model_path': '/home/chery/yuan_ws/models/vgg_face.trt',
                'user_photo_dir': '/home/chery/yuan_ws/src/helmet_detection_cpp/user_photos',
                'conf_threshold': 0.25,
                'nms_threshold': 0.45,
                'distance_threshold': 120.0,
                'frame_skip': 4,
                'publish_image': True,
            }]
        ),
        # 违规警告节点（使用ExecuteProcess启动Python脚本）
        ExecuteProcess(
            cmd=['python3', '/home/chery/yuan_ws/src/helmet_detection_cpp/src/violation_alert_node.py'],
            name='violation_alert_node',
            output='screen'
        )
    ])