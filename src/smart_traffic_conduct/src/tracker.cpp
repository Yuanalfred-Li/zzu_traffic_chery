#include "tracker.hpp"
#include <algorithm>

namespace smart_traffic {

Tracker::Tracker(float iou_threshold, int max_age)
    : iou_threshold_(iou_threshold), max_age_(max_age),
      next_track_id_(1) {
}

void Tracker::reset() {
    active_tracks_.clear();
    next_track_id_ = 1;
}

std::vector<Track> Tracker::update(const std::vector<Box>& detections) {
    // Associate detections to tracks
    auto associations = associateDetectionsToTracks(detections);

    std::vector<bool> matched_tracks(active_tracks_.size(), false);
    std::vector<bool> matched_detections(detections.size(), false);

    // Update matched tracks
    for (const auto& [track_idx, det_idx] : associations) {
        updateTrack(active_tracks_[track_idx], detections[det_idx]);
        matched_tracks[track_idx] = true;
        matched_detections[det_idx] = true;
    }

    // Increment frames_since_seen for unmatched tracks
    for (size_t i = 0; i < active_tracks_.size(); ++i) {
        if (!matched_tracks[i]) {
            active_tracks_[i].frames_since_seen++;
        }
    }

    // Create new tracks for unmatched detections
    for (size_t i = 0; i < detections.size(); ++i) {
        if (!matched_detections[i]) {
            createTrack(detections[i]);
        }
    }

    // Remove lost tracks
    removeLostTracks();

    return active_tracks_;
}

std::vector<std::pair<int, int>> Tracker::associateDetectionsToTracks(
    const std::vector<Box>& detections) {

    std::vector<std::pair<int, int>> associations;

    if (active_tracks_.empty() || detections.empty()) {
        return associations;
    }

    // Greedy matching based on IoU
    std::vector<bool> matched_tracks(active_tracks_.size(), false);
    std::vector<bool> matched_detections(detections.size(), false);

    // Sort detections by score (descending)
    std::vector<int> det_indices(detections.size());
    std::iota(det_indices.begin(), det_indices.end(), 0);
    std::sort(det_indices.begin(), det_indices.end(),
              [&detections](int i, int j) {
                  return detections[i].score > detections[j].score;
              });

    for (int det_idx : det_indices) {
        if (matched_detections[det_idx]) {
            continue;
        }

        float best_iou = iou_threshold_;
        int best_track_idx = -1;

        for (size_t track_idx = 0; track_idx < active_tracks_.size(); ++track_idx) {
            if (matched_tracks[track_idx]) {
                continue;
            }

            float iou = IoUUtils::calculateIoU(active_tracks_[track_idx].box,
                                                  detections[det_idx]);
            if (iou > best_iou) {
                best_iou = iou;
                best_track_idx = track_idx;
            }
        }

        if (best_track_idx >= 0) {
            associations.emplace_back(best_track_idx, det_idx);
            matched_tracks[best_track_idx] = true;
            matched_detections[det_idx] = true;
        }
    }

    return associations;
}

void Tracker::updateTrack(Track& track, const Box& detection) {
    // Exponential moving average for box coordinates
    float alpha = 0.3f;
    track.box.x1 = alpha * detection.x1 + (1.0f - alpha) * track.box.x1;
    track.box.y1 = alpha * detection.y1 + (1.0f - alpha) * track.box.y1;
    track.box.x2 = alpha * detection.x2 + (1.0f - alpha) * track.box.x2;
    track.box.y2 = alpha * detection.y2 + (1.0f - alpha) * track.box.y2;
    track.box.score = detection.score;
    track.box.class_id = detection.class_id;

    track.frame_count++;
    track.frames_since_seen = 0;

    // Update center_y history
    track.center_y_history.push_back(track.box.center_y());
    if (track.center_y_history.size() > 20) {
        track.center_y_history.pop_front();
    }
}

void Tracker::createTrack(const Box& detection) {
    Track new_track(next_track_id_++, detection);
    active_tracks_.push_back(new_track);
}

void Tracker::removeLostTracks() {
    auto it = active_tracks_.begin();
    while (it != active_tracks_.end()) {
        if (it->frames_since_seen > max_age_) {
            it = active_tracks_.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace smart_traffic