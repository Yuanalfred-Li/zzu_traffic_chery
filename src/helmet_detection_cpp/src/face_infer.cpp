#include "face_infer.hpp"
#include "trt_infer.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>

namespace helmet_detection {

void FaceLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::cout << "[FaceInfer] " << msg << std::endl;
    }
}

FaceInferencer::FaceInferencer()
    : db_(nullptr), match_threshold_(0.7f), next_user_id_(1) {
    cudaStreamCreate(&stream_);
}

FaceInferencer::~FaceInferencer() {
    if (buffers_[0]) cudaFree(buffers_[0]);
    if (buffers_[1]) cudaFree(buffers_[1]);
    if (stream_) cudaStreamDestroy(stream_);
    if (db_) sqlite3_close(db_);
}

bool FaceInferencer::loadEngine(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Failed to open face engine file: " << engine_path << std::endl;
        return false;
    }

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) return false;

    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), size));
    if (!engine_) return false;

    context_.reset(engine_->createExecutionContext());
    if (!context_) return false;

    int input_idx = engine_->getBindingIndex("input");
    int output_idx = engine_->getBindingIndex("output");

    nvinfer1::Dims input_dims = engine_->getBindingDimensions(input_idx);
    nvinfer1::Dims output_dims = engine_->getBindingDimensions(output_idx);

    size_t input_size = 1;
    for (int i = 0; i < input_dims.nbDims; ++i) input_size *= input_dims.d[i];
    input_size *= sizeof(float);

    size_t output_size = 1;
    for (int i = 0; i < output_dims.nbDims; ++i) output_size *= output_dims.d[i];
    output_size *= sizeof(float);

    cudaMalloc(&buffers_[0], input_size);
    cudaMalloc(&buffers_[1], output_size);

    std::cout << "Face engine loaded: " << engine_path << std::endl;
    return true;
}

bool FaceInferencer::buildFromONNX(const std::string& onnx_path,
                                    const std::string& engine_path,
                                    int input_width, int input_height) {
    std::string cmd = "/usr/src/tensorrt/bin/trtexec --onnx=" + onnx_path +
                      " --saveEngine=" + engine_path +
                      " --explicitBatch --workspace=1024" +
                      " --inputShapes=input:1x3x" + std::to_string(input_height) +
                      "x" + std::to_string(input_width);

    std::cout << "Building face engine..." << std::endl;
    int ret = system(cmd.c_str());

    if (ret != 0) {
        std::cerr << "Failed to build face engine" << std::endl;
        return false;
    }

    return loadEngine(engine_path);
}

bool FaceInferencer::initDatabase(const std::string& db_path) {
    db_path_ = db_path;

    int rc = sqlite3_open(db_path.c_str(), &db_);
    if (rc != SQLITE_OK) {
        std::cerr << "Cannot open database: " << sqlite3_errmsg(db_) << std::endl;
        return false;
    }

    // Create table if not exists
    const char* sql = "CREATE TABLE IF NOT EXISTS faces ("
                     "id INTEGER PRIMARY KEY AUTOINCREMENT,"
                     "name TEXT NOT NULL,"
                     "face_feature BLOB NOT NULL,"
                     "count INTEGER DEFAULT 1,"
                     "last_time TEXT);";

    char* err_msg = nullptr;
    rc = sqlite3_exec(db_, sql, nullptr, nullptr, &err_msg);
    if (rc != SQLITE_OK) {
        std::cerr << "SQL error: " << err_msg << std::endl;
        sqlite3_free(err_msg);
        return false;
    }

    // Check if database is empty and reset next_user_id_ accordingly
    sql = "SELECT COUNT(*) FROM faces;";
    sqlite3_stmt* check_stmt;
    rc = sqlite3_prepare_v2(db_, sql, -1, &check_stmt, nullptr);
    if (rc == SQLITE_OK) {
        if (sqlite3_step(check_stmt) == SQLITE_ROW) {
            int total_users = sqlite3_column_int(check_stmt, 0);
            if (total_users == 0) {
                // Database is empty, reset next_user_id_ to 1
                next_user_id_ = 1;
                std::cout << "Database is empty, resetting next_user_id_ to 1" << std::endl;
                sqlite3_finalize(check_stmt);

                std::cout << "Database initialized: " << db_path << std::endl;
                return true;
            }
        }
        sqlite3_finalize(check_stmt);
    }

    // Database is not empty, get next user ID
    sql = "SELECT MAX(CAST(SUBSTR(name, 6) AS INTEGER)) FROM faces WHERE name LIKE 'User_%';";
    sqlite3_stmt* stmt;
    rc = sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr);
    if (rc == SQLITE_OK) {
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            next_user_id_ = sqlite3_column_int(stmt, 0) + 1;
        }
        sqlite3_finalize(stmt);
    }

    std::cout << "Database initialized: " << db_path << std::endl;
    std::cout << "Next user ID: " << next_user_id_ << std::endl;
    return true;
}

void FaceInferencer::preprocess(const cv::Mat& face, float* gpu_input,
                                int input_w, int input_h) {
    cv::Mat resized;
    cv::resize(face, resized, cv::Size(input_w, input_h));

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    cv::Mat float_img;
    rgb.convertTo(float_img, CV_32F, 1.0f / 255.0f);

    std::vector<cv::Mat> channels(3);
    cv::split(float_img, channels);

    cv::Mat chw;
    cv::merge(channels, chw);

    cv::Mat reshaped = chw.reshape(1, {input_w * input_h * 3});

    cudaMemcpyAsync(gpu_input, reshaped.ptr<float>(),
                   input_w * input_h * 3 * sizeof(float),
                   cudaMemcpyHostToDevice, stream_);
}

bool FaceInferencer::infer(float* gpu_input, float* gpu_output) {
    if (!context_) return false;

    context_->enqueueV2(buffers_, stream_, nullptr);
    cudaStreamSynchronize(stream_);

    return true;
}

std::vector<float> FaceInferencer::extractFeatures(const cv::Mat& face) {
    if (!engine_ || !context_) {
        return {};
    }

    // Preprocess
    preprocess(face, (float*)buffers_[0], 160, 160);

    // Infer
    if (!infer((float*)buffers_[0], (float*)buffers_[1])) {
        return {};
    }

    // Get output size
    nvinfer1::Dims output_dims = engine_->getBindingDimensions(1);
    size_t output_size = 1;
    for (int i = 0; i < output_dims.nbDims; ++i) {
        output_size *= output_dims.d[i];
    }

    // Copy output to host
    std::vector<float> features(output_size);
    cudaMemcpyAsync(features.data(), buffers_[1],
                   output_size * sizeof(float),
                   cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    // Normalize
    normalizeFeature(features);

    return features;
}

void FaceInferencer::normalizeFeature(std::vector<float>& feature) {
    float norm = 0.0f;
    for (float f : feature) {
        norm += f * f;
    }
    norm = std::sqrt(norm);

    if (norm > 1e-6f) {
        for (float& f : feature) {
            f /= norm;
        }
    }
}

float FaceInferencer::calculateSimilarity(const std::vector<float>& feat1,
                                          const std::vector<float>& feat2) {
    if (feat1.size() != feat2.size()) {
        return 0.0f;
    }

    float dot = 0.0f;
    for (size_t i = 0; i < feat1.size(); ++i) {
        dot += feat1[i] * feat2[i];
    }

    return dot;  // Both vectors are already normalized
}

bool FaceInferencer::matchFace(const std::vector<float>& features,
                               std::string& name, int& count, bool update_count) {
    const char* sql = "SELECT id, name, face_feature, count FROM faces;";
    sqlite3_stmt* stmt;

    int rc = sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr);
    if (rc != SQLITE_OK) {
        std::cerr << "Failed to prepare statement" << std::endl;
        return false;
    }

    float best_similarity = match_threshold_;
    bool found = false;
    int best_id = -1;

    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        int id = sqlite3_column_int(stmt, 0);
        const unsigned char* name_ptr = sqlite3_column_text(stmt, 1);
        const void* blob = sqlite3_column_blob(stmt, 2);
        int blob_size = sqlite3_column_bytes(stmt, 2);

        std::vector<float> db_feat(blob_size / sizeof(float));
        std::memcpy(db_feat.data(), blob, blob_size);

        float similarity = calculateSimilarity(features, db_feat);
        if (similarity > best_similarity) {
            best_similarity = similarity;
            name = reinterpret_cast<const char*>(name_ptr);
            count = sqlite3_column_int(stmt, 3);
            best_id = id;
            found = true;
        }
    }

    sqlite3_finalize(stmt);

    // Update count if found and update_count is true
    if (found && best_id >= 0 && update_count) {
        const char* update_sql = "UPDATE faces SET count = count + 1, last_time = datetime('now') WHERE id = ?;";
        sqlite3_stmt* update_stmt;
        if (sqlite3_prepare_v2(db_, update_sql, -1, &update_stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int(update_stmt, 1, best_id);
            sqlite3_step(update_stmt);
            sqlite3_finalize(update_stmt);
        }
        count++;
    }

    return found;
}

bool FaceInferencer::queryFaceCount(const std::string& name, int& count) {
    const char* sql = "SELECT count FROM faces WHERE name = ?;";
    sqlite3_stmt* stmt;

    int rc = sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr);
    if (rc != SQLITE_OK) {
        std::cerr << "Failed to prepare query statement" << std::endl;
        return false;
    }

    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_STATIC);

    rc = sqlite3_step(stmt);
    if (rc == SQLITE_ROW) {
        count = sqlite3_column_int(stmt, 0);
        sqlite3_finalize(stmt);
        return true;
    }

    sqlite3_finalize(stmt);
    return false;
}

bool FaceInferencer::saveFace(const std::vector<float>& features,
                              const std::string& name) {
    const char* sql = "INSERT INTO faces (name, face_feature, count, last_time) VALUES (?, ?, 1, datetime('now'));";
    sqlite3_stmt* stmt;

    int rc = sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr);
    if (rc != SQLITE_OK) {
        std::cerr << "Failed to prepare insert statement" << std::endl;
        return false;
    }

    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 2, features.data(), features.size() * sizeof(float), SQLITE_STATIC);

    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);

    if (rc != SQLITE_DONE) {
        std::cerr << "Failed to insert face" << std::endl;
        return false;
    }

    return true;
}

bool FaceInferencer::detectFace(const cv::Mat& face_roi, FaceResult& result, bool update_count) {
    // Extract features
    auto features = extractFeatures(face_roi);
    if (features.empty()) {
        return false;
    }

    // Try to match in database
    std::string name;
    int count;
    bool matched = matchFace(features, name, count, update_count);

    if (matched) {
        result.name = name;
        result.count = count;
        result.is_new = false;
    } else {
        // Create new user
        name = "User_" + std::to_string(next_user_id_++);
        if (saveFace(features, name)) {
            result.name = name;
            result.count = 1;
            result.is_new = true;
        } else {
            return false;
        }
    }

    return true;
}

std::vector<std::pair<std::string, int>> FaceInferencer::getAllUserCounts() {
    std::vector<std::pair<std::string, int>> user_counts;

    if (!db_) {
        return user_counts;
    }

    const char* sql = "SELECT name, count FROM faces;";
    sqlite3_stmt* stmt;

    int rc = sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr);
    if (rc != SQLITE_OK) {
        std::cerr << "Failed to prepare select all statement" << std::endl;
        return user_counts;
    }

    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const unsigned char* name_ptr = sqlite3_column_text(stmt, 0);
        int count = sqlite3_column_int(stmt, 1);

        std::string name = reinterpret_cast<const char*>(name_ptr);
        user_counts.push_back({name, count});
    }

    sqlite3_finalize(stmt);

    return user_counts;
}

} // namespace helmet_detection