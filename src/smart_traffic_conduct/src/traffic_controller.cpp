#include "traffic_controller.hpp"
#include <algorithm>
#include <chrono>
#include <ctime>

namespace smart_traffic {

TrafficController::TrafficController()
    : current_phase_(Phase::GREEN),
      phase_start_time_(std::chrono::steady_clock::now()),
      phase_duration_(static_cast<float>(MIN_GREEN)),
      current_green_time_(MIN_GREEN),
      car_counter_(0) {
}

void TrafficController::update(int current_car_count) {
    car_counter_ = current_car_count;

    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<float>(now - phase_start_time_).count();

    if (current_phase_ == Phase::GREEN) {
        // 绿灯阶段：根据实时车流量动态更新绿灯时长
        int new_green_time = calculateGreenTime(car_counter_);
        if (new_green_time != current_green_time_) {
            // 保持已经过去的时间不变，只更新总时长
            current_green_time_ = new_green_time;
            phase_duration_ = std::max(static_cast<float>(new_green_time), elapsed + 1.0f);
        }
        if (elapsed >= phase_duration_) {
            current_phase_ = Phase::YELLOW;
            phase_duration_ = YELLOW_TIME;
            phase_start_time_ = now;
        }
    } else if (current_phase_ == Phase::YELLOW) {
        if (elapsed >= phase_duration_) {
            current_phase_ = Phase::RED;
            phase_duration_ = RED_TIME;
            phase_start_time_ = now;
        }
    } else if (current_phase_ == Phase::RED) {
        if (elapsed >= phase_duration_) {
            current_phase_ = Phase::GREEN;
            current_green_time_ = calculateGreenTime(car_counter_);
            phase_duration_ = static_cast<float>(current_green_time_);
            phase_start_time_ = now;
        }
    }
}

float TrafficController::getPhaseTimer() const {
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<float>(now - phase_start_time_).count();
    float remaining = phase_duration_ - elapsed;
    return std::max(0.0f, remaining);
}

int TrafficController::calculateGreenTime(int car_count) {
    if (car_count <= CAR_LOW) {
        return MIN_GREEN;
    }
    if (car_count >= CAR_HIGH) {
        return MAX_GREEN;
    }
    // Linear interpolation between MIN_GREEN and MAX_GREEN
    float ratio = static_cast<float>(car_count - CAR_LOW) / (CAR_HIGH - CAR_LOW);
    return MIN_GREEN + static_cast<int>(ratio * (MAX_GREEN - MIN_GREEN));
}

void TrafficController::resetCounters() {
    car_counter_ = 0;
}

} // namespace smart_traffic