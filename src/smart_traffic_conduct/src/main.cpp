#include "smart_traffic_node.hpp"
#include <rclcpp/rclcpp.hpp>

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);

    auto node = std::make_shared<smart_traffic::SmartTrafficNode>();

    try {
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_ERROR(node->get_logger(), "Exception in spin: %s", e.what());
    }

    rclcpp::shutdown();
    return 0;
}