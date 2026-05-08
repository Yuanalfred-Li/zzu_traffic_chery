#ifndef FACE_INFER_HPP
#define FACE_INFER_HPP

#include <string>
#include <vector>
#include <memory>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <sqlite3.h>

namespace helmet_detection {

// Forward declaration of FaceLogger class
class FaceLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

struct FaceResult {
    float x, y, w, h;
    std::string name;
    int count;
    bool is_new;
    
    FaceResult() : x(0), y(0), w(0), h(0), count(0), is_new(false) {}
};

class FaceInferencer {
public:
    FaceInferencer();
    ~FaceInferencer();
    
    // Load engine from file
    bool loadEngine(const std::string& engine_path);
    
    // Build engine from ONNX
    bool buildFromONNX(const std::string& onnx_path, const std::string& engine_path,
                       int input_width = 160, int input_height = 160);
    
    // Initialize database
    bool initDatabase(const std::string& db_path = "face_db.db");
    
    // Detect face in ROI
    bool detectFace(const cv::Mat& face_roi, FaceResult& result, bool update_count = true);
    
    // Check if loaded
    bool isLoaded() const { return engine_ != nullptr; }

    // Query face count without updating (for checking cooldown)
    bool queryFaceCount(const std::string& name, int& count);

    // Get all users and their violation counts
    std::vector<std::pair<std::string, int>> getAllUserCounts();

private:
    // Preprocess face
    void preprocess(const cv::Mat& face, float* gpu_input, int input_w, int input_h);
    
    // Run inference
    bool infer(float* gpu_input, float* gpu_output);
    
    // Extract features
    std::vector<float> extractFeatures(const cv::Mat& face);
    
    // Match face in database
    bool matchFace(const std::vector<float>& features, std::string& name, int& count, bool update_count = true);

    // Save face to database
    bool saveFace(const std::vector<float>& features, const std::string& name);
    
    // Calculate cosine similarity
    float calculateSimilarity(const std::vector<float>& feat1, const std::vector<float>& feat2);

    // Normalize feature vector
    void normalizeFeature(std::vector<float>& feature);

    FaceLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    
    void* buffers_[2] = {nullptr, nullptr};
    cudaStream_t stream_;
    
    sqlite3* db_;
    std::string db_path_;
    float match_threshold_;
    int next_user_id_;
};

} // namespace helmet_detection

#endif // FACE_INFER_HPP