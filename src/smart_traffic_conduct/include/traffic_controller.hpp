#ifndef TRAFFIC_CONTROLLER_HPP
#define TRAFFIC_CONTROLLER_HPP

#include <string>
#include <vector>
#include <chrono>
#include <ctime>

namespace smart_traffic {

enum class Phase {
    GREEN,
    YELLOW,
    RED
};

class TrafficController {
public:
    TrafficController();

    // 更新信号灯状态（使用真实时间）
    void update(int current_car_count);

    // 计算绿灯时长
    int calculateGreenTime(int car_count);

    // 获取当前阶段
    Phase getCurrentPhase() const { return current_phase_; }

    // 获取当前阶段的剩余时间（秒）
    float getPhaseTimer() const;

    // 获取当前的绿灯时长
    int getCurrentGreenTime() const { return current_green_time_; }

    // 重置计数器
    void resetCounters();

    // 获取车辆数量
    int getCarCount() const { return car_counter_; }

private:
    // 信号灯参数
    static constexpr int MIN_GREEN = 15;
    static constexpr int MAX_GREEN = 60;
    static constexpr float YELLOW_TIME = 3.0f;
    static constexpr float RED_TIME = 15.0f;
    static constexpr int CAR_LOW = 8;
    static constexpr int CAR_HIGH = 40;

    // 当前状态
    Phase current_phase_;
    std::chrono::steady_clock::time_point phase_start_time_;
    float phase_duration_;
    int current_green_time_;
    int car_counter_;
};

} // namespace smart_traffic

#endif // TRAFFIC_CONTROLLER_HPP