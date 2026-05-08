#include <rclcpp/rclcpp.hpp>
#include "helmet_detection_node.hpp"
#include <signal.h>

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    
    auto node = std::make_shared<helmet_detection::HelmetDetectionNode>();
    
    rclcpp::spin(node);
    
    rclcpp::shutdown();
    return 0;
}