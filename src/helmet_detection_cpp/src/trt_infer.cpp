#include "trt_infer.hpp"
#include <fstream>
#include <iostream>

namespace helmet_detection {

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

bool TensorRTInferencer::buildFromONNX(const std::string& onnx_path,
                                       const std::string& engine_path,
                                       int input_width, int input_height) {
    // Use trtexec to build engine
    std::string cmd = "/usr/src/tensorrt/bin/trtexec --onnx=" + onnx_path +
                      " --saveEngine=" + engine_path +
                      " --explicitBatch --workspace=1024" +
                      " --fp16 --inputShapes=images:1x3x" + 
                      std::to_string(input_height) + "x" + 
                      std::to_string(input_width);
    
    std::cout << "Building engine with command: " << cmd << std::endl;
    int ret = system(cmd.c_str());
    
    if (ret != 0) {
        std::cerr << "Failed to build engine from ONNX" << std::endl;
        return false;
    }
    
    // Load the built engine
    return loadEngine(engine_path);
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

    // std::cout << "Allocated CUDA buffers: input=" << input_size
    //           << " bytes, output=" << output_size << " bytes" << std::endl;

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

    // Debug信息 (commented out to reduce log output)
    // std::cout << "Preprocess: orig=" << orig_w << "x" << orig_h
    //           << ", target=" << input_width << "x" << input_height
    //           << ", forward_scale=" << affine_matrix_.forward_scale
    //           << ", reverse_scale=" << affine_matrix_.reverse_scale << std::endl;

    // std::cout << "Affine matrix - forward: [" << affine_matrix_.forward[0] << "," << affine_matrix_.forward[2]
    //           << "," << affine_matrix_.forward[4] << "," << affine_matrix_.forward[5] << "]" << std::endl;
    // std::cout << "Affine matrix - reverse: [" << affine_matrix_.reverse[0] << "," << affine_matrix_.reverse[2]
    //           << "," << affine_matrix_.reverse[4] << "," << affine_matrix_.reverse[5] << "]" << std::endl;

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
    (void)orig_w;  // 未使用的参数
    (void)orig_h;
    (void)input_w;
    (void)input_h;

    std::vector<Box> boxes;

    // 输出格式: [batch, num_detections, 6]，每个检测结果为 [cx, cy, w, h, obj_conf, class_id]
    // cx, cy 是左上角坐标（相对于letterbox图像），w, h 是宽度和高度
    int num_detections = 300;

    for (int i = 0; i < num_detections; ++i) {
        float* pred = output + i * 6;

        float cx = pred[0];
        float cy = pred[1];
        float w = pred[2];
        float h = pred[3];
        float obj_conf = pred[4];
        int class_id = static_cast<int>(pred[5]);

        // 根据置信度和类别ID过滤
        if (obj_conf < conf_threshold || class_id < 0 || class_id > 2) {
            continue;
        }

        // 模型输出格式: [cx, cy, w, h, conf, class_id]
        // 模型输出的坐标需要除以5才能得到正确的letterbox空间坐标
        const float MODEL_SCALE = 4.0f;

        // 将模型输出转换为letterbox空间坐标
        float letterbox_cx = cx;
        float letterbox_cy = cy;
        float letterbox_w = w / MODEL_SCALE;
        float letterbox_h = h / MODEL_SCALE;

        // cx, cy是左上角坐标，计算框的四个角点（在letterbox图像空间中）
        float letterbox_x1 = letterbox_cx;
        float letterbox_y1 = letterbox_cy;
        float letterbox_x2 = letterbox_cx + letterbox_w;
        float letterbox_y2 = letterbox_cy + letterbox_h;

        // 使用逆向仿射变换，将检测框坐标映射回原始图像空间
        float orig_x1, orig_y1, orig_x2, orig_y2;

        ImagePreProcess::affineTransformation(
            affine_matrix_.reverse,
            static_cast<int>(letterbox_x1),
            static_cast<int>(letterbox_y1),
            &orig_x1,
            &orig_y1);

        ImagePreProcess::affineTransformation(
            affine_matrix_.reverse,
            static_cast<int>(letterbox_x2),
            static_cast<int>(letterbox_y2),
            &orig_x2,
            &orig_y2);

        // Debug: 打印第一个检测框的变换过程
        if (boxes.empty()) {
            std::cout << "Coordinate transformation:" << std::endl;
            std::cout << "  Model raw: cx=" << cx << ", cy=" << cy << ", w=" << w << ", h=" << h << std::endl;
            std::cout << "  After /5: cx=" << letterbox_cx << ", cy=" << letterbox_cy
                      << ", w=" << letterbox_w << ", h=" << letterbox_h << std::endl;
            std::cout << "  Letterbox coords: [" << letterbox_x1 << "," << letterbox_y1
                      << "," << letterbox_x2 << "," << letterbox_y2 << "]" << std::endl;
            std::cout << "  Reverse matrix: [" << affine_matrix_.reverse[0] << "," << affine_matrix_.reverse[2]
                      << "," << affine_matrix_.reverse[4] << "," << affine_matrix_.reverse[5] << "]" << std::endl;
            std::cout << "  Original coords: [" << orig_x1 << "," << orig_y1
                      << "," << orig_x2 << "," << orig_y2 << "]" << std::endl;
            std::cout << "  Box size: " << (orig_x2 - orig_x1) << "x" << (orig_y2 - orig_y1) << std::endl;
        }

        boxes.emplace_back(orig_x1, orig_y1, orig_x2, orig_y2, obj_conf, class_id);
    }

    // 应用NMS
    boxes = IoUUtils::nms(boxes, nms_threshold);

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

} // namespace helmet_detection