#ifndef TRACKER_HPP
#define TRACKER_HPP

#include <vector>
#include <map>
#include <memory>
#include <deque>
#include <chrono>
#include <algorithm>
#include <string>
#include "iou_utils.hpp"

namespace helmet_detection {

struct Track {
    int track_id;
    Box box;
    int frame_count;
    std::chrono::steady_clock::time_point last_seen;
    bool is_violation;
    std::string face_name;
    int face_count;
    
    Track() : track_id(-1), frame_count(0), is_violation(false), face_count(0) {}
    
    Track(int id, const Box& b) 
        : track_id(id), box(b), frame_count(1), is_violation(false), face_count(0) {
        last_seen = std::chrono::steady_clock::now();
    }
};

class Tracker {
public:
    Tracker(float iou_threshold = 0.3f, int max_age = 30);
    
    // Update tracker with new detections
    std::vector<Track> update(const std::vector<Box>& detections);
    
    // Get active tracks
    const std::vector<Track>& getActiveTracks() const { return active_tracks_; }
    
    // Get violation count
    int getViolationCount() const { return violation_count_; }
    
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
    int violation_count_;
};

} // namespace helmet_detection

#endif // TRACKER_HPP