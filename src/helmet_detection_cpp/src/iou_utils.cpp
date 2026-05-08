#include "iou_utils.hpp"

namespace helmet_detection {

float IoUUtils::calculateIoU(const Box& box1, const Box& box2) {
    float inter_area = intersectionArea(box1, box2);
    float union_area = box1.area() + box2.area() - inter_area;
    
    if (union_area < 1e-6f) {
        return 0.0f;
    }
    
    return inter_area / union_area;
}

float IoUUtils::calculateDistanceSq(const Box& box1, const Box& box2) {
    float dx = box1.center_x() - box2.center_x();
    float dy = box1.center_y() - box2.center_y();
    return dx * dx + dy * dy;
}

bool IoUUtils::isInside(const Box& box, float x, float y) {
    return x >= box.x1 && x <= box.x2 && y >= box.y1 && y <= box.y2;
}

float IoUUtils::intersectionArea(const Box& box1, const Box& box2) {
    float x1 = std::max(box1.x1, box2.x1);
    float y1 = std::max(box1.y1, box2.y1);
    float x2 = std::min(box1.x2, box2.x2);
    float y2 = std::min(box1.y2, box2.y2);
    
    if (x2 <= x1 || y2 <= y1) {
        return 0.0f;
    }
    
    return (x2 - x1) * (y2 - y1);
}

std::vector<Box> IoUUtils::nms(const std::vector<Box>& boxes, float iou_threshold) {
    if (boxes.empty()) {
        return {};
    }
    
    std::vector<int> indices(boxes.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    // Sort by score (descending)
    std::sort(indices.begin(), indices.end(),
              [&boxes](int i1, int i2) {
                  return boxes[i1].score > boxes[i2].score;
              });
    
    std::vector<bool> suppressed(boxes.size(), false);
    std::vector<Box> result;
    
    for (size_t i = 0; i < indices.size(); ++i) {
        int idx = indices[i];
        if (suppressed[idx]) {
            continue;
        }
        
        result.push_back(boxes[idx]);
        
        // Suppress boxes with higher IoU
        for (size_t j = i + 1; j < indices.size(); ++j) {
            int idx2 = indices[j];
            if (suppressed[idx2]) {
                continue;
            }
            
            float iou = calculateIoU(boxes[idx], boxes[idx2]);
            if (iou > iou_threshold) {
                suppressed[idx2] = true;
            }
        }
    }
    
    return result;
}

bool IoUUtils::isRiderOnVehicle(const Box& rider, const Box& vehicle, float distance_threshold) {
    // Check distance between centers
    float dist_sq = calculateDistanceSq(rider, vehicle);
    float threshold_sq = distance_threshold * distance_threshold;
    
    // Rider should be above the vehicle
    bool above_vehicle = rider.center_y() < vehicle.center_y() + 20.0f;
    
    return dist_sq < threshold_sq && above_vehicle;
}

std::vector<bool> IoUUtils::matchRidersToVehicles(
    const std::vector<Box>& riders,
    const std::vector<Box>& vehicles,
    float distance_threshold) {
    
    std::vector<bool> is_rider(riders.size(), false);
    
    for (size_t i = 0; i < riders.size(); ++i) {
        for (const auto& vehicle : vehicles) {
            if (isRiderOnVehicle(riders[i], vehicle, distance_threshold)) {
                is_rider[i] = true;
                break;
            }
        }
    }
    
    return is_rider;
}

} // namespace helmet_detection