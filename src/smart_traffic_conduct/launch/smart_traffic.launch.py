from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # Get the package share directory
    pkg_share = get_package_share_directory('smart_traffic_conduct')

    # Path to the TensorRT engine file
    engine_path = os.path.join(
        os.path.expanduser('/home/chery/yuan_ws/models'),
        'smart_traffic.trt'
    )

    return LaunchDescription([
        Node(
            package='smart_traffic_conduct',
            executable='smart_traffic_node',
            name='smart_traffic_node',
            output='screen',
            parameters=[{
                'engine_path': engine_path,
                'camera_topic': '/a031_camera_1/image_raw',
                'result_topic': '/smart_traffic_result',
                'image_result_topic': '/smart_traffic_image_result',
                'conf_threshold': 0.3,
                'iou_threshold': 0.45,
                'input_width': 640,
                'input_height': 640,
                'line_y': 200,
            }],
            remappings=[
                # Add any remappings if needed
            ],
        )
    ])