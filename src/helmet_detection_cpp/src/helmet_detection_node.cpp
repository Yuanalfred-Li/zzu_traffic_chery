#include "helmet_detection_node.hpp"
#include <fstream>
#include <chrono>
#include <unordered_map>
#include <filesystem>

namespace helmet_detection {

HelmetDetectionNode::HelmetDetectionNode()
    : Node("helmet_detection_node"),
      running_(true),
      frame_counter_(0),
      total_violations_(0) {
    
    setupParameters();
    
    if (!initialize()) {
        RCLCPP_ERROR(this->get_logger(), "Failed to initialize helmet detection node");
        return;
    }
    
    setupROSInterfaces();
    setupThreading();
    
    RCLCPP_INFO(this->get_logger(), "Helmet Detection Node initialized successfully");
}

HelmetDetectionNode::~HelmetDetectionNode() {
    running_ = false;
    queue_cv_.notify_all();
    
    if (inference_thread_.joinable()) {
        inference_thread_.join();
    }
}

bool HelmetDetectionNode::initialize() {
    // Initialize YOLO inferencer
    yolo_inferencer_ = std::make_unique<TensorRTInferencer>();
    
    std::string helmet_engine_path = "/home/chery/yuan_ws/models/helmet.trt";
    std::string helmet_onnx_path = "/home/chery/yuan_ws/models/yolo26-helmet.onnx";
    
    // Try to load engine first, then build from ONNX if not exists
    if (std::ifstream(helmet_engine_path).good()) {
        RCLCPP_INFO(this->get_logger(), "Loading helmet engine from: %s", helmet_engine_path.c_str());
        if (!yolo_inferencer_->loadEngine(helmet_engine_path)) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load helmet engine");
            return false;
        }
    } else {
        RCLCPP_INFO(this->get_logger(), "Building helmet engine from ONNX...");
        if (!yolo_inferencer_->buildFromONNX(helmet_onnx_path, helmet_engine_path, 640, 640)) {
            RCLCPP_ERROR(this->get_logger(), "Failed to build helmet engine from ONNX");
            return false;
        }
    }
    
    // Initialize tracker
    tracker_ = std::make_unique<Tracker>(0.3f, 30); // IoU threshold=0.3, max_age=30 frames

    // Initialize face inferencer
    face_inferencer_ = std::make_unique<FaceInferencer>();

    std::string face_engine_path = face_model_path_;
    std::string face_onnx_path = face_model_path_.substr(0, face_model_path_.find_last_of('.')) + ".onnx";
    std::string db_path = std::filesystem::path(user_photo_dir_).parent_path() / "face_db.db";

    // Try to load face engine
    if (std::ifstream(face_engine_path).good()) {
        RCLCPP_INFO(this->get_logger(), "Loading face engine from: %s", face_engine_path.c_str());
        if (!face_inferencer_->loadEngine(face_engine_path)) {
            RCLCPP_WARN(this->get_logger(), "Failed to load face engine, face detection will be skipped");
            face_inferencer_.reset();
        } else {
            // Initialize database
            if (!face_inferencer_->initDatabase(db_path)) {
                RCLCPP_WARN(this->get_logger(), "Failed to initialize face database");
            } else {
                RCLCPP_INFO(this->get_logger(), "Face detection enabled with database: %s", db_path.c_str());
            }
        }
    } else {
        RCLCPP_WARN(this->get_logger(), "Face engine not found: %s, face detection will be skipped", face_engine_path.c_str());
        face_inferencer_.reset();
    }

    // Create user photos directory
    std::error_code ec;
    std::filesystem::create_directories(user_photo_dir_, ec);
    if (ec) {
        RCLCPP_WARN(this->get_logger(), "Failed to create user photos directory: %s", ec.message().c_str());
    } else {
        RCLCPP_INFO(this->get_logger(), "User photos directory: %s", user_photo_dir_.c_str());
    }

    return true;
}

void HelmetDetectionNode::setupParameters() {
    this->declare_parameter("image_topic", "/a031_camera_2/image_raw");
    this->declare_parameter("conf_threshold", 0.45);
    this->declare_parameter("nms_threshold", 0.45);
    this->declare_parameter("distance_threshold", 120.0);
    this->declare_parameter("frame_skip", 4);
    this->declare_parameter("publish_image", true);
    this->declare_parameter("face_model_path", "/home/chery/yuan_ws/models/vgg_face.trt");
    this->declare_parameter("user_photo_dir", "/home/chery/yuan_ws/src/helmet_detection_cpp/user_photos");

    image_topic_ = this->get_parameter("image_topic").as_string();
    conf_threshold_ = this->get_parameter("conf_threshold").as_double();
    nms_threshold_ = this->get_parameter("nms_threshold").as_double();
    distance_threshold_ = this->get_parameter("distance_threshold").as_double();
    frame_skip_ = this->get_parameter("frame_skip").as_int();
    publish_image_ = this->get_parameter("publish_image").as_bool();
    face_model_path_ = this->get_parameter("face_model_path").as_string();
    user_photo_dir_ = this->get_parameter("user_photo_dir").as_string();

    RCLCPP_INFO(this->get_logger(), "Parameters: conf=%.2f, distance=%.1f, skip=%d",
                conf_threshold_, distance_threshold_, frame_skip_);
}

void HelmetDetectionNode::setupROSInterfaces() {
    // Subscribe to image topic
    auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic_, qos,
        std::bind(&HelmetDetectionNode::imageCallback, this, std::placeholders::_1));
    
    // Publish result
    result_pub_ = this->create_publisher<std_msgs::msg::String>("/violation_result", 10);
    
    // Publish annotated image
    image_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/violation_image", 10);
    
    // Publish face counter
    face_counter_pub_ = this->create_publisher<std_msgs::msg::String>("/violation_face_counter", 10);
    
    RCLCPP_INFO(this->get_logger(), "Subscribed to: %s", image_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Publishing to: /violation_result, /violation_image, /violation_face_counter");
}

void HelmetDetectionNode::setupThreading() {
    inference_thread_ = std::thread(&HelmetDetectionNode::inferenceWorker, this);
}

void HelmetDetectionNode::imageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
    frame_counter_++;
    
    if (frame_counter_ % frame_skip_ != 0) {
        return;
    }
    
    try {
        InferenceTask task;
        task.image = cv_bridge::toCvCopy(msg, "bgr8")->image;
        task.frame_id = frame_counter_;
        
        std::lock_guard<std::mutex> lock(queue_mutex_);
        
        // Limit queue size
        if (task_queue_.size() < 3) {
            task_queue_.push(task);
            queue_cv_.notify_one();
        }
        
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
    }
}

void HelmetDetectionNode::inferenceWorker() {
    while (running_) {
        InferenceTask task;
        
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this] { return !task_queue_.empty() || !running_; });
            
            if (!running_) {
                break;
            }
            
            if (task_queue_.empty()) {
                continue;
            }
            
            task = task_queue_.front();
            task_queue_.pop();
        }
        
        processFrame(task);
    }
}

void HelmetDetectionNode::processFrame(const InferenceTask& task) {
    auto start = std::chrono::high_resolution_clock::now();
    
    int orig_h = task.image.rows;
    int orig_w = task.image.cols;
    
    // Get input dimensions from model (should be 640x640)
    int input_w = 640, input_h = 640;
    
    // Get buffers from YOLO inferencer
    auto* buffers = yolo_inferencer_->getBuffers();
    float* gpu_input = static_cast<float*>(buffers[0]);
    float* gpu_output = static_cast<float*>(buffers[1]);
    
    // Get stream
    cudaStream_t stream = yolo_inferencer_->getStream();
    
    // Preprocess
    yolo_inferencer_->preprocess(task.image, gpu_input, input_w, input_h);
    
    // Infer
    yolo_inferencer_->infer();
    
    // Determine output size (output: 1 x 300 x 6)
    const int num_detections = 300;
    const int detection_size = 6;
    const size_t output_size = num_detections * detection_size;
    
    // Copy output from GPU
    std::vector<float> output_data(output_size);
    cudaMemcpyAsync(output_data.data(), gpu_output, output_size * sizeof(float),
                   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    
    // Postprocess
    auto boxes = yolo_inferencer_->postprocessYOLO(output_data.data(), orig_w, orig_h,
                                                     input_w, input_h,
                                                     conf_threshold_, nms_threshold_);

    // Debug: print number of detections (commented out to reduce log output)
    // RCLCPP_INFO(this->get_logger(), "Detected %zu boxes", boxes.size());
    // for (size_t i = 0; i < std::min(boxes.size(), size_t(5)); ++i) {
    //     RCLCPP_INFO(this->get_logger(), "Box %zu: class=%d, conf=%.3f, coords=[%.1f,%.1f,%.1f,%.1f]",
    //                i, boxes[i].class_id, boxes[i].score, boxes[i].x1, boxes[i].y1, boxes[i].x2, boxes[i].y2);
    // }
    
    // Detect violations
    std::vector<Box> riders_without_helmet;
    detectViolations(boxes, riders_without_helmet);
    
    // Update tracker
    auto tracks = tracker_->update(boxes);
    
    // Draw results
    cv::Mat annotated_image;
    if (publish_image_) {
        annotated_image = drawResults(task.image, boxes, tracks);
    }
    
    // Prepare violation result: violation:true/false;count
    std::ostringstream violation_result;
    violation_result << "violation:" << riders_without_helmet.size();

    // Prepare face counter message: User_N:count (only for current frame violations)
    std::ostringstream face_counter;
    std::string face_counter_result;

    if (face_inferencer_) {
        // Detect faces on current violations and get results
        detectFacesOnViolations(task.image, riders_without_helmet, face_counter_result);
        face_counter << face_counter_result;
    } else {
        face_counter << "No face detection enabled";
    }

    // Publish results
    {
        auto result_msg = std_msgs::msg::String();
        result_msg.data = violation_result.str();
        result_pub_->publish(result_msg);
    }

    {
        auto face_counter_msg = std_msgs::msg::String();
        face_counter_msg.data = face_counter.str();
        face_counter_pub_->publish(face_counter_msg);
    }
    
    if (publish_image_) {
        try {
            std_msgs::msg::Header header;
            header.frame_id = "camera";
            header.stamp = this->now();
            auto image_msg = cv_bridge::CvImage(header, "bgr8", annotated_image).toImageMsg();
            image_pub_->publish(*image_msg);
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to convert image: %s", e.what());
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    RCLCPP_DEBUG(this->get_logger(), "Frame processed in %ld ms", duration);
}

void HelmetDetectionNode::detectViolations(const std::vector<Box>& boxes,
                                           std::vector<Box>& riders_without_helmet) {
    // Separate boxes by class
    std::vector<Box> vehicles;
    std::vector<Box> persons_helmet;
    std::vector<Box> persons_no_helmet;
    
    for (const auto& box : boxes) {
        if (box.class_id == 2) { // two_wheel
            vehicles.push_back(box);
        } else if (box.class_id == 0) { // helmet
            persons_helmet.push_back(box);
        } else if (box.class_id == 1) { // no_helmet
            persons_no_helmet.push_back(box);
        }
    }
    
    // Match riders to vehicles
    auto is_rider_helmet = IoUUtils::matchRidersToVehicles(persons_helmet, vehicles, distance_threshold_);
    auto is_rider_no_helmet = IoUUtils::matchRidersToVehicles(persons_no_helmet, vehicles, distance_threshold_);
    
    // Collect riders without helmet
    for (size_t i = 0; i < persons_no_helmet.size(); ++i) {
        if (is_rider_no_helmet[i]) {
            riders_without_helmet.push_back(persons_no_helmet[i]);
        }
    }
}

void HelmetDetectionNode::detectFacesOnViolations(const cv::Mat& image,
                                                    const std::vector<Box>& violations,
                                                    std::string& face_counter_result) {
    if (!face_inferencer_ || violations.empty()) {
        face_counter_result = "";
        return;
    }

    // Cooldown map using user name as key (not coordinates)
    static std::unordered_map<std::string, std::chrono::system_clock::time_point> user_cooldown;
    auto now = std::chrono::system_clock::now();

    std::ostringstream face_info;
    bool first_user = true;

    for (const auto& violation : violations) {
        // Extract face ROI from the violation box
        int x = static_cast<int>(violation.x1);
        int y = static_cast<int>(violation.y1);
        int w = static_cast<int>(violation.x2 - violation.x1);
        int h = static_cast<int>(violation.y2 - violation.y1);

        // Ensure ROI is within image bounds
        x = std::max(0, x);
        y = std::max(0, y);
        w = std::min(w, image.cols - x);
        h = std::min(h, image.rows - y);

        if (w <= 0 || h <= 0) {
            continue;
        }

        cv::Mat face_roi = image(cv::Rect(x, y, w, h));

        // Detect face in ROI (only once)
        FaceResult result;

        // First, detect without updating count to get the user name
        if (face_inferencer_->detectFace(face_roi, result, false)) {
            // Check cooldown for this specific user (by name, not coordinates)
            auto last_update = user_cooldown.find(result.name);
            bool in_cooldown = false;

            if (last_update != user_cooldown.end()) {
                auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - last_update->second).count();
                if (duration < 15) {  // 15 second cooldown for this specific user
                    in_cooldown = true;
                }
            }

            if (!in_cooldown) {
                // Store whether this is a newly created user
                bool is_newly_created = result.is_new;

                // Only update count if this is NOT a newly created user
                if (!is_newly_created) {
                    // Existing user: update count in database
                    FaceResult update_result;
                    if (face_inferencer_->detectFace(face_roi, update_result, true)) {
                        user_cooldown[result.name] = now;
                        result.count = update_result.count;
                        RCLCPP_INFO(this->get_logger(), "[UPDATE] %s | Count: %d", result.name.c_str(), result.count);
                    }
                } else {
                    // Newly created user: count is already 1 from first detection
                    user_cooldown[result.name] = now;
                    
                    // Save face photo
                    auto timestamp = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
                    std::string photo_path = user_photo_dir_ + "/" + result.name + "_" + std::to_string(timestamp) + ".jpg";
                    cv::imwrite(photo_path, face_roi);
                    RCLCPP_INFO(this->get_logger(), "[NEW] %s | Count: %d | Saved: %s", result.name.c_str(), result.count, photo_path.c_str());
                }
            } else {
                // User is in cooldown, just use existing count from database
                int current_count = 0;
                if (face_inferencer_->queryFaceCount(result.name, current_count)) {
                    result.count = current_count;
                    RCLCPP_INFO(this->get_logger(), "[COOLDOWN] %s | Count: %d (not updated)", result.name.c_str(), current_count);
                }
            }

            // Add to face_info output for current frame
            if (!first_user) face_info << ", ";
            face_info << result.name << ":" << result.count;
            first_user = false;
        }
    }

    if (first_user) {
        face_counter_result = "No violations in current frame";
    } else {
        face_counter_result = face_info.str();
    }
}

cv::Mat HelmetDetectionNode::drawResults(const cv::Mat& image,
                                          const std::vector<Box>& boxes,
                                          const std::vector<Track>& tracks) {
    cv::Mat result = image.clone();
    
    // Define colors
    cv::Scalar color_helmet(0, 255, 0);      // Green
    cv::Scalar color_no_helmet(0, 0, 255);   // Red
    cv::Scalar color_vehicle(255, 255, 0);   // Cyan
    cv::Scalar color_violation(255, 0, 255); // Magenta
    
    // Draw boxes
    for (const auto& box : boxes) {
        cv::Scalar color;
        std::string label;
        
        if (box.class_id == 0) {
            color = color_helmet;
            label = "helmet";
        } else if (box.class_id == 1) {
            color = color_no_helmet;
            label = "no_helmet";
        } else if (box.class_id == 2) {
            color = color_vehicle;
            label = "two_wheel";
        } else {
            color = cv::Scalar(255, 255, 255);
            label = "unknown";
        }
        
        cv::Rect rect(cv::Point(box.x1, box.y1), cv::Point(box.x2, box.y2));
        cv::rectangle(result, rect, color, 2);
        
        std::string text = label + " " + std::to_string(box.score).substr(0, 4);
        cv::putText(result, text, cv::Point(box.x1, box.y1 - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
    }
    
    // Draw track IDs and violations
    for (const auto& track : tracks) {
        if (track.is_violation) {
            cv::Rect rect(cv::Point(track.box.x1, track.box.y1),
                         cv::Point(track.box.x2, track.box.y2));
            cv::rectangle(result, rect, color_violation, 3);
            
            std::string label = "VIOLATION ID:" + std::to_string(track.track_id);
            cv::putText(result, label, cv::Point(track.box.x1, track.box.y1 - 25),
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, color_violation, 2);
        }
    }
    
    // Face drawing skipped - not implemented yet
    
    // Draw statistics
    int vehicle_count = 0, helmet_count = 0, no_helmet_count = 0;
    for (const auto& box : boxes) {
        if (box.class_id == 2) vehicle_count++;
        else if (box.class_id == 0) helmet_count++;
        else if (box.class_id == 1) no_helmet_count++;
    }
    
    std::string stats = "V:" + std::to_string(vehicle_count) +
                       " H:" + std::to_string(helmet_count) +
                       " NH:" + std::to_string(no_helmet_count) +
                       " Total VIOL:" + std::to_string(tracker_->getViolationCount());
    
    cv::Rect stats_rect(5, result.rows - 35, result.cols - 10, 30);
    cv::rectangle(result, stats_rect, cv::Scalar(0, 0, 0), -1);
    cv::putText(result, stats, cv::Point(10, result.rows - 12),
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
    
    // Draw violation warning
    if (!tracks.empty()) {
        int violation_count = 0;
        for (const auto& track : tracks) {
            if (track.is_violation) violation_count++;
        }
        
        if (violation_count > 0) {
            std::string warning = "VIOLATION: " + std::to_string(violation_count) + " rider(s) without helmet!";
            cv::putText(result, warning, cv::Point(10, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
        }
    }
    
    return result;
}

} // namespace helmet_detection