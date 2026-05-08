#include "smart_traffic_node.hpp"
#include <fstream>
#include <chrono>
#include <sstream>
#include <memory>

namespace smart_traffic {

SmartTrafficNode::SmartTrafficNode()
    : Node("smart_traffic_node"),
      car_counter_(0) {

    // Declare and get parameters
    this->declare_parameter("engine_path", "/home/chery/yuan_ws/models/smart_traffic.trt");
    this->declare_parameter("camera_topic", "/a031_camera_1/image_raw");
    this->declare_parameter("result_topic", "/smart_traffic_result");
    this->declare_parameter("image_result_topic", "/smart_traffic_image_result");
    this->declare_parameter("conf_threshold", 0.3f);
    this->declare_parameter("iou_threshold", 0.45f);
    this->declare_parameter("input_width", 640);
    this->declare_parameter("input_height", 640);
    this->declare_parameter("line_y", 200);

    engine_path_ = this->get_parameter("engine_path").as_string();
    camera_topic_ = this->get_parameter("camera_topic").as_string();
    result_topic_ = this->get_parameter("result_topic").as_string();
    image_result_topic_ = this->get_parameter("image_result_topic").as_string();
    conf_threshold_ = this->get_parameter("conf_threshold").as_double();
    iou_threshold_ = this->get_parameter("iou_threshold").as_double();
    input_width_ = this->get_parameter("input_width").as_int();
    input_height_ = this->get_parameter("input_height").as_int();
    line_y_ = this->get_parameter("line_y").as_int();

    // Vehicle class IDs (COCO dataset): car=2, motorcycle=3, bus=5, truck=7
    vehicle_classes_ = {2, 3, 5, 7};

    // Vehicle class names for display
    vehicle_class_names_ = {
        "car", "motorcycle", "bus", "truck"
    };

    // Pre-allocate output buffer
    // YOLOv8 output format: [1, 84, 8400] = 1 * 84 * 8400 floats
    int num_predictions = 8400;
    int output_values_per_pred = 84;  // 4 bbox + 80 class scores
    int total_output_size = num_predictions * output_values_per_pred;
    output_buffer_.resize(total_output_size);

    // Initialize the node
    if (!initialize()) {
        RCLCPP_ERROR(this->get_logger(), "Failed to initialize smart traffic node");
        return;
    }

    // Setup ROS2 interfaces
    setupROSInterfaces();

    RCLCPP_INFO(this->get_logger(), "Smart Traffic Node initialized successfully");
}

SmartTrafficNode::~SmartTrafficNode() {
    RCLCPP_INFO(this->get_logger(), "Smart Traffic Node shutting down");
}

bool SmartTrafficNode::initialize() {
    // Initialize YOLO inferencer
    yolo_inferencer_ = std::make_unique<TensorRTInferencer>();

    if (std::ifstream(engine_path_).good()) {
        RCLCPP_INFO(this->get_logger(), "Loading YOLO engine from: %s", engine_path_.c_str());
        if (!yolo_inferencer_->loadEngine(engine_path_)) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load YOLO engine");
            return false;
        }
    } else {
        RCLCPP_ERROR(this->get_logger(), "Engine file not found: %s", engine_path_.c_str());
        return false;
    }

    // Initialize tracker (max_age=1 表示消失1帧即删除)
    tracker_ = std::make_unique<Tracker>(0.3f, 1);

    // Initialize traffic controller
    traffic_controller_ = std::make_unique<TrafficController>();

    return true;
}

void SmartTrafficNode::setupROSInterfaces() {
    // QoS profiles
    rclcpp::QoS qos_best_effort(10);
    qos_best_effort.reliability(rclcpp::ReliabilityPolicy::BestEffort);

    rclcpp::QoS qos_reliable(10);
    qos_reliable.reliability(rclcpp::ReliabilityPolicy::Reliable);

    // Create subscribers
    image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        camera_topic_,
        qos_best_effort,
        std::bind(&SmartTrafficNode::image_callback, this, std::placeholders::_1)
    );

    // Create publishers
    result_pub_ = this->create_publisher<std_msgs::msg::String>(
        result_topic_,
        qos_reliable
    );

    image_result_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
        image_result_topic_,
        qos_best_effort
    );

    RCLCPP_INFO(this->get_logger(), "Subscribed to topic: %s", camera_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Publishing results to: %s", result_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Publishing images to: %s", image_result_topic_.c_str());
}

void SmartTrafficNode::image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
    try {
        // Convert ROS Image to OpenCV Image (use shared pointer to avoid copy)
        cv_ptr_ = cv_bridge::toCvShare(msg, "bgr8");
        processFrame(cv_ptr_->image);
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Image conversion failed: %s", e.what());
    }
}

void SmartTrafficNode::processFrame(const cv::Mat& frame) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Get input dimensions
    int input_w, input_h;
    yolo_inferencer_->getInputDims(input_w, input_h);

    // Preprocess
    yolo_inferencer_->preprocess(frame,
                                  static_cast<float*>(yolo_inferencer_->getBuffers()[0]),
                                  input_w, input_h);

    // Inference
    yolo_inferencer_->infer();

    // Copy output from device to host (use pre-allocated buffer)
    cudaMemcpyAsync(output_buffer_.data(),
                    yolo_inferencer_->getBuffers()[1],
                    output_buffer_.size() * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    yolo_inferencer_->getStream());

    cudaStreamSynchronize(yolo_inferencer_->getStream());

    // Postprocess
    std::vector<Box> detections = yolo_inferencer_->postprocessYOLO(
        output_buffer_.data(),
        frame.cols,
        frame.rows,
        input_w,
        input_h,
        conf_threshold_,
        iou_threshold_
    );

    // Filter for vehicle classes only
    std::vector<Box> vehicle_detections;
    for (const auto& det : detections) {
        if (std::find(vehicle_classes_.begin(), vehicle_classes_.end(), det.class_id) != vehicle_classes_.end()) {
            vehicle_detections.push_back(det);
        }
    }

    // Update tracker
    std::vector<Track> tracks = tracker_->update(vehicle_detections);

    // 实时车流量 = 当前帧检测到的车辆数
    int current_car_count = static_cast<int>(vehicle_detections.size());

    // Update traffic light controller with real-time car count
    traffic_controller_->update(current_car_count);

    // Draw results
    cv::Mat result_frame = frame.clone();
    drawResults(result_frame, tracks);

    // Publish traffic result
    publishTrafficResult();

    // Publish result image
    try {
        auto image_msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", result_frame).toImageMsg();
        image_result_pub_->publish(*image_msg);
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Image publishing failed: %s", e.what());
    }
}

void SmartTrafficNode::drawResults(cv::Mat& frame, const std::vector<Track>& tracks) {
    // Draw detection line
    cv::line(frame, cv::Point(0, line_y_), cv::Point(frame.cols, line_y_), cv::Scalar(0, 0, 255), 2);

    // Draw tracks
    for (const auto& track : tracks) {
        const auto& box = track.box;

        // Get class name
        std::string class_name = "unknown";
        for (size_t i = 0; i < vehicle_classes_.size(); ++i) {
            if (box.class_id == vehicle_classes_[i]) {
                class_name = vehicle_class_names_[i];
                break;
            }
        }

        // Draw bounding box
        cv::rectangle(frame,
                      cv::Point(static_cast<int>(box.x1), static_cast<int>(box.y1)),
                      cv::Point(static_cast<int>(box.x2), static_cast<int>(box.y2)),
                      cv::Scalar(0, 255, 0), 2);

        // Draw track ID, class name, and confidence
        std::ostringstream label_stream;
        int confidence_percent = static_cast<int>(box.score * 100);
        label_stream << "ID:" << track.track_id << " " << class_name << " " << confidence_percent << "%";
        std::string label = label_stream.str();
        cv::putText(frame, label,
                   cv::Point(static_cast<int>(box.x1), static_cast<int>(box.y1) - 6),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
    }

    // Draw traffic light info
    std::string phase_str;
    switch (traffic_controller_->getCurrentPhase()) {
        case Phase::GREEN: phase_str = "GREEN"; break;
        case Phase::YELLOW: phase_str = "YELLOW"; break;
        case Phase::RED: phase_str = "RED"; break;
    }

    cv::putText(frame, "CarCount: " + std::to_string(traffic_controller_->getCarCount()),
               cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 0), 2);

    cv::putText(frame, "GreenTime: " + std::to_string(traffic_controller_->getCurrentGreenTime()) + "s",
               cv::Point(20, 80), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 0), 2);

    cv::putText(frame, "Phase: " + phase_str + " | " + std::to_string(traffic_controller_->getPhaseTimer()).substr(0, 4) + "s",
               cv::Point(20, 120), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 255), 2);
}

void SmartTrafficNode::publishTrafficResult() {
    std_msgs::msg::String result_msg;

    std::ostringstream oss;
    oss << "car_count: " << traffic_controller_->getCarCount() << "\n";

    std::string phase_str;
    switch (traffic_controller_->getCurrentPhase()) {
        case Phase::GREEN: phase_str = "GREEN"; break;
        case Phase::YELLOW: phase_str = "YELLOW"; break;
        case Phase::RED: phase_str = "RED"; break;
    }

    oss << "phase: " << phase_str << "\n";
    oss << "phase_timer: " << traffic_controller_->getPhaseTimer() << "s\n";
    oss << "green_time: " << traffic_controller_->getCurrentGreenTime() << "s";

    result_msg.data = oss.str();
    result_pub_->publish(result_msg);
}

} // namespace smart_traffic