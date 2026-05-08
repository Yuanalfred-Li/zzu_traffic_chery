"""
订阅violation_face_counter话题，检测同一人员多次违规并触发相应提示。

功能：
- 解析违规计数信息（User_N:count格式）
- 跟踪每个用户的违规次数
- 当某个用户连续违规达到不同等级时触发语音和动作：
  - 1次：第一次警告
  - 2次：第二次警告
  - 3次：第三次警告
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import requests
import threading
import re
import time


class ViolationAlertNode(Node):
    def __init__(self):
        super().__init__('violation_alert_node')

        # 订阅违规计数话题
        self.subscription = self.create_subscription(
            String,
            '/violation_face_counter',
            self.violation_callback,
            10
        )

        # 存储每个用户上次触发警告的违规次数
        # 格式: {'User_1': 1, 'User_2': 2}
        self.user_last_alert_level = {}

        # 全局防抖动机制
        self.last_trigger_time = 0  # 上次触发的时间戳
        self.trigger_lock = threading.Lock()  # 触发锁，防止并发触发
        self.alert_cooldown = 5.0  # 播报完成后的冷却时间（秒）

        # 违规次数阈值配置（每5次一个循环）
        # 1-3次：特定提示
        # 4、5次：通用提示
        self.ALERT_CONFIGS = {
            1: {
                'tts_content': '为了您的安全，请佩戴安全头盔',
                'arm_motion_name': 'Traffic_Stop',
                'description': '首次警告（循环第1次）'
            },
            2: {
                'tts_content': '您已违规两次，下次将进行安全教育',
                'arm_motion_name': 'Traffic_Stop',
                'description': '第二次警告（循环第2次）'
            },
            3: {
                'tts_content': '您近期已有三次违规行为，请靠边停车接受安全教育',
                'arm_motion_name': 'Traffic_Stop',
                'description': '第三次警告（循环第3次）'
            },
            4: {
                'tts_content': '您近期已多次未佩戴头盔，请注意安全',
                'arm_motion_name': 'Traffic_Stop',
                'description': '多次警告（循环第4、5次）'
            },
            5: {
                'tts_content': '您近期已多次未佩戴头盔，请注意安全',
                'arm_motion_name': 'Traffic_Stop',
                'description': '多次警告（循环第4、5次）'
            }
        }

        # API配置
        self.tts_url = 'http://192.168.11.1:8888/mgcs/tts/play_tts'
        self.arm_url = 'http://192.168.11.1:8888/mgcs/motion/arm_motion_start'

        self.get_logger().info('Violation Alert Node initialized')
        self.get_logger().info(f'Subscribed to /violation_face_counter')
        self.get_logger().info(f'Alert cycle: 5 violations per cycle')
        self.get_logger().info(f'Global cooldown: {self.alert_cooldown} seconds after each alert')

    def violation_callback(self, msg):
        """处理违规计数消息"""
        data = msg.data.strip()

        # 忽略无违规的情况
        if data == "No violations in current frame" or not data:
            return

        self.get_logger().info(f'Received violation data: {data}')

        # 解析违规计数信息（格式: User_1:5, User_2:3, User_3:1）
        violations = self.parse_violation_data(data)

        # 检查每个用户是否需要触发警告
        for user_name, count in violations.items():
            self.check_and_trigger_alert(user_name, count)

    def parse_violation_data(self, data):
        """
        解析违规计数数据
        格式: User_1:5, User_2:3, User_3:1
        返回: {'User_1': 5, 'User_2': 3, 'User_3': 1}
        """
        violations = {}

        # 使用正则表达式匹配所有 User_N:count 模式
        pattern = r'(User_\d+):(\d+)'
        matches = re.findall(pattern, data)

        for user_name, count_str in matches:
            try:
                count = int(count_str)
                violations[user_name] = count
            except ValueError:
                self.get_logger().warning(f'Invalid count for {user_name}: {count_str}')

        return violations

    def check_and_trigger_alert(self, user_name, count):
        """
        检查用户是否需要触发警告（带全局防抖动和循环逻辑）

        Args:
            user_name: 用户名称（User_N）
            count: 当前违规次数
        """
        # 获取当前时间
        current_time = time.time()

        # 检查全局冷却期（防抖动）
        with self.trigger_lock:
            time_since_last_trigger = current_time - self.last_trigger_time
            if time_since_last_trigger < self.alert_cooldown:
                # 还在冷却期内，忽略这次触发
                self.get_logger().debug(
                    f'[防抖动] 距离上次播报仅 {time_since_last_trigger:.2f} 秒，不足 {self.alert_cooldown} 秒，忽略触发'
                )
                return

        # 计算循环等级（每5次一个循环）
        # 例如：1->1, 2->2, 3->3, 4->4, 5->5, 6->1, 7->2, ...
        cycle_count = count % 5
        if cycle_count == 0:
            cycle_count = 5  # 5的倍数时使用等级5

        # 根据循环等级选择警告配置
        if cycle_count in self.ALERT_CONFIGS:
            config = self.ALERT_CONFIGS[cycle_count]
        else:
            return  # 不应该执行到这里

        # 获取该用户上次的违规次数
        last_count = self.user_last_alert_level.get(user_name, 0)

        # 计算上次违规时的循环等级
        last_cycle = last_count % 5
        if last_cycle == 0:
            last_cycle = 5

        # 如果循环等级相同，说明已经触发过，不再重复触发
        # 注意：我们比较的是实际的违规次数，而不是循环等级
        # 因为同一个循环等级可能对应不同的违规次数（如6和11都是循环等级1）
        if last_count > 0 and last_count % 5 == count % 5:
            # 检查是否在同一个循环周期内
            # 例如：1->1（同周期），6->7（同周期）
            if (count - 1) // 5 == (last_count - 1) // 5:
                self.get_logger().debug(
                    f'[已触发] {user_name} 在循环等级 {cycle_count} 已触发过'
                )
                return

        # 触发警告
        self.get_logger().info(
            f'[触发警告] {user_name} 违规 {count} 次（循环等级 {cycle_count}）- {config["description"]}'
        )

        # 尝试获取锁
        with self.trigger_lock:
            # 双重检查：防止在等待锁时被其他线程触发
            time_since_last_trigger = time.time() - self.last_trigger_time
            if time_since_last_trigger < self.alert_cooldown:
                self.get_logger().info('[防抖动] 冷却期内，取消触发')
                return

            # 更新触发时间
            self.last_trigger_time = time.time()

        # 使用线程执行HTTP请求，避免阻塞回调
        alert_thread = threading.Thread(
            target=self.execute_alert,
            args=(user_name, config)
        )
        alert_thread.start()

        # 更新该用户的违规次数
        self.user_last_alert_level[user_name] = count

    def execute_alert(self, user_name, config):
        """
        执行警告：发送TTS语音和机械臂动作请求

        Args:
            user_name: 用户名称
            config: 警告配置（包含tts_content和arm_motion_name）
        """
        self.get_logger().info(
            f'执行警告 - {user_name}: {config["description"]}'
        )

        # 发送TTS语音请求
        tts_data = {
            "lang": "cn",
            "tts_content": config['tts_content']
        }

        try:
            tts_response = requests.post(
                self.tts_url,
                json=tts_data,
                headers={'Content-Type': 'application/json'}
            )
            self.get_logger().info(f'TTS request status: {tts_response.status_code}')
            self.get_logger().info(f'TTS response: {tts_response.text}')
        except Exception as e:
            self.get_logger().error(f'Error executing TTS request: {str(e)}')

        # 发送机械臂动作请求
        arm_data = {
            "arm_motion_name": config['arm_motion_name']
        }

        try:
            arm_response = requests.post(
                self.arm_url,
                json=arm_data,
                headers={'Content-Type': 'application/json'}
            )
            self.get_logger().info(f'Arm motion request status: {arm_response.status_code}')
            self.get_logger().info(f'Arm motion response: {arm_response.text}')
        except Exception as e:
            self.get_logger().error(f'Error executing arm motion request: {str(e)}')

        self.get_logger().info(
            f'[播报完成] {user_name} 的警告已执行完成，等待 {self.alert_cooldown} 秒冷却期'
        )


def main(args=None):
    print("Starting violation_alert_node...")
    rclpy.init(args=args)
    violation_alert_node = ViolationAlertNode()

    try:
        print("Violation Alert Node started successfully")
        print("Waiting for violation counter messages...")

        # 主循环
        while rclpy.ok():
            rclpy.spin_once(violation_alert_node, timeout_sec=0.1)

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        violation_alert_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()