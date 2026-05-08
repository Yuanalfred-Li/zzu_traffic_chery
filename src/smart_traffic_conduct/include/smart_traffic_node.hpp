#ifndef SMART_TRAFFIC_NODE_HPP
#define SMART_TRAFFIC_NODE_HPP

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <cv_bridge/cv_bridge.h>
#include <memory>
#include <mutex>
#include "trt_infer.hpp"
#include "tracker.hpp"
#include "traffic_controller.hpp"

namespace smart_traffic {

class SmartTrafficNode : public rclcpp::Node {
public:
    SmartTrafficNode();
    ~SmartTrafficNode();

private:
    // Initialize the node
    bool initialize();

    // Setup ROS2 interfaces
    void setupROSInterfaces();

    // Image callback
    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg);

    // Process frame
    void processFrame(const cv::Mat& frame);

    // Draw results on frame
    void drawResults(cv::Mat& frame, const std::vector<Track>& tracks);

    // Publish traffic light results
    void publishTrafficResult();

    // TensorRT inferencer
    std::unique_ptr<TensorRTInferencer> yolo_inferencer_;

    // Tracker
    std::unique_ptr<Tracker> tracker_;

    // Traffic controller
    std::unique_ptr<TrafficController> traffic_controller_;

    // ROS2 subscribers and publishers
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_result_pub_;

    // CvBridge shared pointer
    cv_bridge::CvImageConstPtr cv_ptr_;

    // Pre-allocated output buffer to avoid repeated allocation
    std::vector<float> output_buffer_;

    // Mutex for thread safety
    std::mutex mutex_;

    // Vehicle class IDs (COCO dataset): car=2, motorcycle=3, bus=5, truck=7
    std::vector<int> vehicle_classes_;

    // Vehicle class names for display
    std::vector<std::string> vehicle_class_names_;

    // Parameters
    std::string engine_path_;
    std::string camera_topic_;
    std::string result_topic_;
    std::string image_result_topic_;
    float conf_threshold_;
    float iou_threshold_;
    int input_width_;
    int input_height_;
    int line_y_;

    // Car counter (for debugging)
    int car_counter_;
};

} // namespace smart_traffic

#endif // SMART_TRAFFIC_NODE_HPP