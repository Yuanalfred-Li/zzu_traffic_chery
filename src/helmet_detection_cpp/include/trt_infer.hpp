#ifndef TRT_INFER_HPP
#define TRT_INFER_HPP

#include <string>
#include <vector>
#include <memory>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include "iou_utils.hpp"
#include "trt_image_preprocess.hpp"

namespace helmet_detection {

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

class TensorRTInferencer {
public:
    TensorRTInferencer();
    ~TensorRTInferencer();
    
    // Load engine from file
    bool loadEngine(const std::string& engine_path);
    
    // Build engine from ONNX
    bool buildFromONNX(const std::string& onnx_path, const std::string& engine_path,
                       int input_width = 640, int input_height = 480);
    
    // Preprocess image
    void preprocess(const cv::Mat& img, float* gpu_input, int input_width, int input_height);
    
    // Run inference
    bool infer();
    
    // Postprocess YOLO output
    std::vector<Box> postprocessYOLO(float* output, int orig_w, int orig_h,
                                     int input_w, int input_h,
                                     float conf_threshold = 0.45f,
                                     float nms_threshold = 0.45f);
    
    // Check if engine is loaded
    bool isLoaded() const { return engine_ != nullptr; }
    
    // Get input dimensions
    void getInputDims(int& w, int& h) const;
    
    // Get CUDA buffers
    void** getBuffers() { return buffers_; }
    
    // Get CUDA stream
    cudaStream_t getStream() const { return stream_; }
    
private:
    // Allocate CUDA buffers
    bool allocateBuffers();
    
    // Free CUDA buffers
    void freeBuffers();
    
    Logger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    
    void* buffers_[2] = {nullptr, nullptr};
    int input_index_ = 0;
    int output_index_ = 0;
    cudaStream_t stream_;

    // 仿射变换参数（用于准确的坐标转换）
    ImagePreProcess::TransInfo trans_;
    ImagePreProcess::AffineMatrix affine_matrix_;
};

} // namespace helmet_detection

#endif // TRT_INFER_HPP