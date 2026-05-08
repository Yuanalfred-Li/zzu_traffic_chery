#include "trt_infer.hpp"
#include <fstream>
#include <iostream>
#include <cmath>

namespace smart_traffic {

void Logger::log(Severity severity, const char* msg) noexcept {
    // Only log warnings and errors
    if (severity <= Severity::kWARNING) {
        std::cout << "[TensorRT] " << msg << std::endl;
    }
}

TensorRTInferencer::TensorRTInferencer() : stream_(nullptr) {
    cudaStreamCreate(&stream_);
}

TensorRTInferencer::~TensorRTInferencer() {
    freeBuffers();
    if (stream_) {
        cudaStreamDestroy(stream_);
    }
}

bool TensorRTInferencer::loadEngine(const std::string& engine_path) {
    // Read engine file
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Failed to open engine file: " << engine_path << std::endl;
        return false;
    }

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    // Create runtime and engine
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), size));
    if (!engine_) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        std::cerr << "Failed to create execution context" << std::endl;
        return false;
    }

    // Get input/output indices
    input_index_ = engine_->getBindingIndex("images");
    output_index_ = engine_->getBindingIndex("output0");

    // Allocate buffers
    if (!allocateBuffers()) {
        return false;
    }

    std::cout << "Engine loaded successfully from: " << engine_path << std::endl;
    return true;
}

bool TensorRTInferencer::allocateBuffers() {
    // Get input and output dimensions
    nvinfer1::Dims input_dims = engine_->getBindingDimensions(input_index_);
    nvinfer1::Dims output_dims = engine_->getBindingDimensions(output_index_);

    // Calculate sizes
    size_t input_size = 1;
    for (int i = 0; i < input_dims.nbDims; ++i) {
        input_size *= input_dims.d[i];
    }
    input_size *= sizeof(float);

    size_t output_size = 1;
    for (int i = 0; i < output_dims.nbDims; ++i) {
        output_size *= output_dims.d[i];
    }
    output_size *= sizeof(float);

    // Allocate CUDA memory
    cudaMalloc(&buffers_[input_index_], input_size);
    cudaMalloc(&buffers_[output_index_], output_size);

    std::cout << "Allocated CUDA buffers: input=" << input_size
              << " bytes, output=" << output_size << " bytes" << std::endl;

    return true;
}

void TensorRTInferencer::freeBuffers() {
    for (int i = 0; i < 2; ++i) {
        if (buffers_[i]) {
            cudaFree(buffers_[i]);
            buffers_[i] = nullptr;
        }
    }
}

void TensorRTInferencer::preprocess(const cv::Mat& img, float* gpu_input,
                                   int input_width, int input_height) {
    // 获取原始图像尺寸
    int orig_h = img.rows;
    int orig_w = img.cols;

    // 初始化变换信息
    trans_ = ImagePreProcess::TransInfo(orig_w, orig_h, input_width, input_height);

    // 初始化仿射变换矩阵
    affine_matrix_.init(trans_);

    // 使用GPU加速的预处理（等比例缩放、BGR转RGB、归一化）
    ImagePreProcess::keepRatioResizeBGR2RGBNormalizeGpu(
        img, gpu_input, input_height, input_width, trans_, affine_matrix_);
}

bool TensorRTInferencer::infer() {
    if (!context_ || !buffers_[0] || !buffers_[1]) {
        std::cerr << "Engine not properly initialized" << std::endl;
        return false;
    }

    context_->enqueueV2(buffers_, stream_, nullptr);
    cudaStreamSynchronize(stream_);

    return true;
}

std::vector<Box> TensorRTInferencer::postprocessYOLO(float* output, int orig_w, int orig_h,
                                                       int input_w, int input_h,
                                                       float conf_threshold,
                                                       float nms_threshold) {
    std::vector<Box> boxes;

    // YOLOv8输出格式: [1, 84, 8400]
    // 84 = 4 (bbox) + 80 (classes)
    // 8400 = 80 * 80 + 40 * 40 + 20 * 20 (anchor points)
    int num_classes = 80;
    int num_predictions = 8400;
    int output_size_per_pred = num_classes + 4;  // 每个预测84个float

    // 交通工具类别: car=2, motorcycle=3, bus=5, truck=7
    std::vector<int> vehicle_classes = {2, 3, 5, 7};


    for (int i = 0; i < num_predictions; ++i) {
        // YOLOv8 输出格式 [1, 84, 8400]，按 CHW 排列
        float cx = output[i];
        float cy = output[i + num_predictions];
        float w = output[i + 2 * num_predictions];
        float h = output[i + 3 * num_predictions];

        // 只处理交通工具类别
        float max_vehicle_score = -1.0f;
        int max_vehicle_class_id = -1;

        for (int v : vehicle_classes) {
            if (v < num_classes) {
                float score = output[i + (4 + v) * num_predictions];
                if (score > max_vehicle_score) {
                    max_vehicle_score = score;
                    max_vehicle_class_id = v;
                }
            }
        }

        if (max_vehicle_score < conf_threshold || max_vehicle_class_id < 0) {
            continue;
        }

        // 转换到左上角坐标（letterbox空间）
        float letterbox_x1 = cx - w / 2.0f;
        float letterbox_y1 = cy - h / 2.0f;
        float letterbox_x2 = cx + w / 2.0f;
        float letterbox_y2 = cy + h / 2.0f;

        // 坐标裁剪到有效范围
        letterbox_x1 = std::max(0.0f, std::min(letterbox_x1, static_cast<float>(input_w)));
        letterbox_y1 = std::max(0.0f, std::min(letterbox_y1, static_cast<float>(input_h)));
        letterbox_x2 = std::max(0.0f, std::min(letterbox_x2, static_cast<float>(input_w)));
        letterbox_y2 = std::max(0.0f, std::min(letterbox_y2, static_cast<float>(input_h)));

        if (letterbox_x2 <= letterbox_x1 || letterbox_y2 <= letterbox_y1) {
            continue;
        }

        // 使用逆向仿射变换，将letterbox坐标映射回原始图像空间
        float orig_x1, orig_y1, orig_x2, orig_y2;

        ImagePreProcess::affineTransformation(
            affine_matrix_.reverse,
            letterbox_x1,
            letterbox_y1,
            &orig_x1,
            &orig_y1);

        ImagePreProcess::affineTransformation(
            affine_matrix_.reverse,
            letterbox_x2,
            letterbox_y2,
            &orig_x2,
            &orig_y2);

        // 裁剪到原始图像范围
        orig_x1 = std::max(0.0f, std::min(orig_x1, static_cast<float>(orig_w)));
        orig_y1 = std::max(0.0f, std::min(orig_y1, static_cast<float>(orig_h)));
        orig_x2 = std::max(0.0f, std::min(orig_x2, static_cast<float>(orig_w)));
        orig_y2 = std::max(0.0f, std::min(orig_y2, static_cast<float>(orig_h)));

        boxes.emplace_back(orig_x1, orig_y1, orig_x2, orig_y2, max_vehicle_score, max_vehicle_class_id);
    }

    static int frame_count = 0;
    if (++frame_count % 30 == 0) {
        std::cout << "Before NMS: " << boxes.size() << " vehicle detections" << std::endl;
    }

    // 应用NMS
    boxes = IoUUtils::nms(boxes, nms_threshold);

    if (frame_count % 30 == 0) {
        std::cout << "After NMS: " << boxes.size() << " vehicle detections" << std::endl;
    }

    return boxes;
}

void TensorRTInferencer::getInputDims(int& w, int& h) const {
    if (engine_) {
        nvinfer1::Dims dims = engine_->getBindingDimensions(input_index_);
        // Assuming NCHW format
        if (dims.nbDims >= 4) {
            w = dims.d[3];
            h = dims.d[2];
        }
    }
}

} // namespace smart_traffic