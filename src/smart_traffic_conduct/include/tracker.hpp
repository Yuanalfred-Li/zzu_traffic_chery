#ifndef TRACKER_HPP
#define TRACKER_HPP

#include <vector>
#include <map>
#include <memory>
#include <deque>
#include <chrono>
#include <algorithm>
#include "iou_utils.hpp"

namespace smart_traffic {

struct Track {
    int track_id;
    Box box;
    int frame_count;
    int frames_since_seen;  // 连续未匹配的帧数
    std::deque<float> center_y_history;

    Track() : track_id(-1), frame_count(0), frames_since_seen(0) {}

    Track(int id, const Box& b)
        : track_id(id), box(b), frame_count(1), frames_since_seen(0) {
        center_y_history.push_back(box.center_y());
    }
};

class Tracker {
public:
    Tracker(float iou_threshold = 0.3f, int max_age = 1);

    // Update tracker with new detections
    std::vector<Track> update(const std::vector<Box>& detections);

    // Get active tracks
    const std::vector<Track>& getActiveTracks() const { return active_tracks_; }

    // Reset tracker
    void reset();

private:
    // Associate detections to tracks
    std::vector<std::pair<int, int>> associateDetectionsToTracks(
        const std::vector<Box>& detections);

    // Update track state
    void updateTrack(Track& track, const Box& detection);

    // Create new track
    void createTrack(const Box& detection);

    // Remove lost tracks
    void removeLostTracks();

    float iou_threshold_;
    int max_age_;
    int next_track_id_;
    std::vector<Track> active_tracks_;
};

} // namespace smart_traffic

#endif // TRACKER_HPP