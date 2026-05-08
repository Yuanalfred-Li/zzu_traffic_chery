#ifndef HELMET_DETECTION_NODE_HPP
#define HELMET_DETECTION_NODE_HPP

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <memory>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <fstream>
#include "trt_infer.hpp"
#include "face_infer.hpp"
#include "iou_utils.hpp"
#include "tracker.hpp"

namespace helmet_detection {

struct InferenceTask {
    cv::Mat image;
    int frame_id;
};

class HelmetDetectionNode : public rclcpp::Node {
public:
    HelmetDetectionNode();
    ~HelmetDetectionNode();

private:
    // Parameters
    std::string image_topic_;
    std::string helmet_model_path_;
    std::string face_model_path_;
    std::string user_photo_dir_;
    float conf_threshold_;
    float nms_threshold_;
    float distance_threshold_;
    int frame_skip_;
    bool publish_image_;
    
    // Components
    std::unique_ptr<TensorRTInferencer> yolo_inferencer_;
    std::unique_ptr<FaceInferencer> face_inferencer_;
    std::unique_ptr<Tracker> tracker_;
    
    // ROS interfaces
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr face_counter_pub_;
    
    // Image conversion (no cv_bridge_ member, use functions directly)
    
    // Threading
    std::queue<InferenceTask> task_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::thread inference_thread_;
    std::atomic<bool> running_;
    int frame_counter_;
    
    // Statistics
    int total_violations_;
    
    // Initialize components
    bool initialize();
    
    // Declare and get parameters
    void setupParameters();
    
    // Setup ROS publishers and subscribers
    void setupROSInterfaces();
    
    // Setup threading
    void setupThreading();
    
    // Image callback
    void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg);
    
    // Inference worker thread
    void inferenceWorker();
    
    // Process single frame
    void processFrame(const InferenceTask& task);
    
    // Detect violations
    void detectViolations(const std::vector<Box>& boxes,
                          std::vector<Box>& riders_without_helmet);
    
    // Run face detection on violations
    void detectFacesOnViolations(const cv::Mat& image,
                                  const std::vector<Box>& violations,
                                  std::string& face_counter_result);
    
    // Draw results on image
    cv::Mat drawResults(const cv::Mat& image,
                        const std::vector<Box>& boxes,
                        const std::vector<Track>& tracks);
    
    // Publish results
    void publishResults(const std::string& result,
                        const cv::Mat& annotated_image,
                        const std::string& face_counter);
};

} // namespace helmet_detection

#endif // HELMET_DETECTION_NODE_HPP