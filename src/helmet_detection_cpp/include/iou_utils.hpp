#ifndef IOU_UTILS_HPP
#define IOU_UTILS_HPP

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace helmet_detection {

struct Box {
    float x1, y1, x2, y2;
    float score;
    int class_id;
    
    Box() : x1(0), y1(0), x2(0), y2(0), score(0), class_id(-1) {}
    Box(float x1_, float y1_, float x2_, float y2_, float s, int cid)
        : x1(x1_), y1(y1_), x2(x2_), y2(y2_), score(s), class_id(cid) {}
    
    float area() const {
        return std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    }
    
    float center_x() const { return (x1 + x2) * 0.5f; }
    float center_y() const { return (y1 + y2) * 0.5f; }
};

class IoUUtils {
public:
    // Calculate IoU between two boxes
    static float calculateIoU(const Box& box1, const Box& box2);
    
    // Calculate squared distance between box centers
    static float calculateDistanceSq(const Box& box1, const Box& box2);
    
    // Check if point is inside box
    static bool isInside(const Box& box, float x, float y);
    
    // NMS (Non-Maximum Suppression)
    static std::vector<Box> nms(const std::vector<Box>& boxes, float iou_threshold);
    
    // Match riders to vehicles based on distance threshold
    static std::vector<bool> matchRidersToVehicles(
        const std::vector<Box>& riders,
        const std::vector<Box>& vehicles,
        float distance_threshold);
        
    // Check if rider is on a specific vehicle
    static bool isRiderOnVehicle(const Box& rider, const Box& vehicle, float distance_threshold);

private:
    // Calculate intersection area
    static float intersectionArea(const Box& box1, const Box& box2);
};

} // namespace helmet_detection

#endif // IOU_UTILS_HPP