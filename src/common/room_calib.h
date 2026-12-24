// Room calibration: measurements the tracker takes while the app asks for them, in two phases.
//   hidden:  the user's hands are out of view and they look around: what the detector and the hand check say about
//            the room alone (the highest palm score of each detector run, the check scores of what it took for a hand).
//   visible: the user moves their hands in view: the same scores on real hands, and the hand's size.
// The app writes the phase to a command file (room_calibration_file: "hidden", "visible", "pause", "hidden+" or "visible+" to go on
// after a pause, "done" or "cancel"); the daemon
// reads it every quarter of a second, and while it measures writes <room_calibration_file>.live: the detector's runs so far
// ("runs N") and what it takes for a hand in the room ("suspect eye dir hits palm check", tracking space). On "done" it writes the settings the room calls for to user_config (read after
// tracker.conf, kept across updates) and a report next to the command file (<room_calibration_file>.result), and the app
// restarts the tracker so the settings apply.
// Also measured, but used for nothing yet (logged and reported, to see first whether it tells hands from other things):
// the grey level of the palm and of what is just past the wrist (a sleeve), relative to the picture's mean, in the
// infrared tracking cameras.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace fht::calib {

enum Phase { kOff = 0, kHidden = 1, kVisible = 2 };

struct PhaseData {
    std::vector<float> palm_max;  // per detector run: highest palm score of any anchor (no threshold)
    std::vector<float> presence;  // per hand check of a followed find: MediaPipe's presence
    std::vector<float> skin, past_wrist;  // palm / past-the-wrist grey, relative to the picture's mean
    int runs = 0;
};

// Where a followed hand was in a searching camera's image during the visible phase: its middle, its length (wrist to
// middle fingertip) and the quarter turn that puts its fingers up for the palm detector.
struct ZoneSample {
    float cx, cy, len;
    int turn;
};

// Hidden phase: something in the room that the palm detector takes for a hand: seen from `eye` (the camera, in the tracking
// space) in the direction `dir`; how many detector runs fired there, the best palm score, the best hand check.
struct Suspect {
    float eye[3], dir[3];
    int hits;
    float palm, check;
};

struct State {
    std::mutex m;
    std::vector<Suspect> suspects;
    Phase phase = kOff;
    PhaseData d[3];
    float hand_scale = 0;  // the tracker's hand size (x generic) during the visible phase
    std::map<std::string, std::vector<ZoneSample>> zones;  // per camera name
    std::map<std::string, std::pair<int, int>> sizes;     // per camera name: image width, height
};

inline State& state() {
    static State s;
    return s;
}
inline Phase phase() {
    std::lock_guard<std::mutex> l(state().m);
    return state().phase;
}
inline void set_phase(Phase p, bool more = false) {  // more: goes on with what was measured before a pause
    std::lock_guard<std::mutex> l(state().m);
    state().phase = p;
    if (more) return;
    if (p != kOff) state().d[p] = PhaseData{};
    if (p == kHidden) state().suspects.clear();
    if (p == kVisible) state().hand_scale = 0, state().zones.clear();
}
inline void add_palm_max(float s) {
    std::lock_guard<std::mutex> l(state().m);
    if (state().phase != kOff && state().d[state().phase].palm_max.size() < 20000) state().d[state().phase].palm_max.push_back(s);
}
inline void add_presence(float p) {
    std::lock_guard<std::mutex> l(state().m);
    if (state().phase != kOff && state().d[state().phase].presence.size() < 20000) state().d[state().phase].presence.push_back(p);
}
// Detector runs so far in this phase: the app counts a part of the room as looked at only once enough of them ran there.
inline int runs() {
    std::lock_guard<std::mutex> l(state().m);
    return static_cast<int>(state().d[state().phase == kVisible ? kVisible : kHidden].palm_max.size());
}
// A find of one detector run while the hands are hidden. The same thing: within 8 degrees of where it was seen before.
inline void add_suspect(const float eye[3], const float dir[3], float palm, float check) {
    std::lock_guard<std::mutex> l(state().m);
    if (state().phase != kHidden) return;
    for (Suspect& s : state().suspects)
        if (s.dir[0] * dir[0] + s.dir[1] * dir[1] + s.dir[2] * dir[2] > 0.99027f) {
            ++s.hits, s.palm = std::max(s.palm, palm), s.check = std::max(s.check, check);
            return;
        }
    if (state().suspects.size() < 200) state().suspects.push_back({{eye[0], eye[1], eye[2]}, {dir[0], dir[1], dir[2]}, 1, palm, check});
}
inline std::vector<Suspect> suspects() {
    std::lock_guard<std::mutex> l(state().m);
    return state().suspects;
}
inline void add_grey(float skin, float past) {
    std::lock_guard<std::mutex> l(state().m);
    if (state().phase == kOff) return;
    PhaseData& d = state().d[state().phase];
    if (d.skin.size() < 20000) d.skin.push_back(skin), d.past_wrist.push_back(past);
}
// The search zones (mediapipe_search_zones): 0 whole image, 1-9 half-size tiles (3x3, row-major), 10-13 quadrants of
// 0.6 (TL, BL, TR, BR), 14-22 third-size tiles (3x3). Square: centre and side in pixels.
inline bool zone_square(int id, float W, float H, float& cx, float& cy, float& side) {
    const float L = std::max(W, H);
    if (id == 0) cx = W / 2, cy = H / 2, side = L;
    else if (id >= 1 && id <= 9) cx = ((id - 1) % 3 + 1) * W / 4, cy = ((id - 1) / 3 + 1) * H / 4, side = L / 2;
    else if (id >= 10 && id <= 13) cx = (id <= 11 ? 0.3f : 0.7f) * W, cy = ((id - 10) % 2 ? 0.7f : 0.3f) * H, side = 0.6f * L;
    else if (id >= 14 && id <= 22) cx = ((id - 14) % 3 + 0.5f) * W / 3, cy = ((id - 14) / 3 + 0.5f) * H / 3, side = L / 3;
    else return false;
    return true;
}
// The quarter turn (0-3) that puts a hand pointing (dx, dy) in the image (wrist to knuckle) fingers-up for the palm
// detector: its input's "up" is the image's up, right, down, left for 0, 1, 2, 3 (mp_hands.cpp, detect_palms).
inline int upright_turn(float dx, float dy) {
    const float d[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
    int best = 0;
    float bv = -2;
    for (int k = 0; k < 4; ++k) {
        const float v = dx * d[k][0] + dy * d[k][1];
        if (v > bv) bv = v, best = k;
    }
    return best;
}
inline void add_zone_sample(const std::string& cam, int W, int H, float cx, float cy, float len, int turn) {
    std::lock_guard<std::mutex> l(state().m);
    if (state().phase != kVisible) return;
    auto& v = state().zones[cam];
    if (v.size() < 5000) v.push_back({cx, cy, len, turn});
    state().sizes[cam] = {W, H};
}
// A search step (zone, turn) finds a hand when the hand is well inside the zone, at a size the palm detector sees
// (its length 15-70% of the zone's side), turned fingers-up.
inline bool step_covers(int zone, int turn, int W, int H, const ZoneSample& s) {
    float cx, cy, side;
    if (!zone_square(zone, static_cast<float>(W), static_cast<float>(H), cx, cy, side)) return false;
    const float r = s.len / side;
    return turn == s.turn && r >= 0.15f && r <= 0.7f && std::fabs(s.cx - cx) < 0.35f * side && std::fabs(s.cy - cy) < 0.35f * side;
}
// The camera's own search order: the steps that cover the most of the user's hands first (greedy), until 95% are
// covered or 8 steps, then the rest of `base` (the general order), max_steps in all. "zone:turn zone:turn ...".
inline std::string zone_order(const std::vector<ZoneSample>& smp, int W, int H, const std::vector<std::pair<int, int>>& base,
                              int max_steps = 18) {
    if (smp.size() < 20) return "";
    std::vector<char> covered(smp.size(), 0);
    std::vector<std::pair<int, int>> order;
    size_t done = 0;
    while (order.size() < 8 && done < smp.size() * 95 / 100) {
        int bz = -1, bt = 0;
        size_t bn = 0;
        for (int z = 0; z <= 22; ++z)
            for (int t = 0; t < 4; ++t) {
                size_t n = 0;
                for (size_t i = 0; i < smp.size(); ++i) n += !covered[i] && step_covers(z, t, W, H, smp[i]);
                if (n > bn) bn = n, bz = z, bt = t;
            }
        if (bz < 0 || bn < smp.size() / 50) break;  // what's left is scattered: the general order has it
        order.push_back({bz, bt});
        for (size_t i = 0; i < smp.size(); ++i)
            if (!covered[i] && step_covers(bz, bt, W, H, smp[i])) covered[i] = 1, ++done;
    }
    for (const auto& b : base)
        if (static_cast<int>(order.size()) < max_steps && std::find(order.begin(), order.end(), b) == order.end())
            order.push_back(b);
    std::string o;
    for (const auto& st : order) o += (o.empty() ? "" : " ") + std::to_string(st.first) + ":" + std::to_string(st.second);
    return o;
}

inline void set_hand_scale(float s) {
    std::lock_guard<std::mutex> l(state().m);
    if (state().phase == kVisible) state().hand_scale = s;
}

// q-quantile (0-1) of v, -1 when empty.
inline float quantile(std::vector<float> v, float q) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5f));
    return v[i];
}

// Mean grey (0-255) of an 8-bit image in a disk, -1 if the disk is off the picture.
inline float disk_mean(const uint8_t* px, int w, int h, int stride, float cx, float cy, float r) {
    if (r < 2) r = 2;
    double sum = 0;
    int n = 0;
    for (int y = static_cast<int>(cy - r); y <= static_cast<int>(cy + r); ++y) {
        if (y < 0 || y >= h) continue;
        for (int x = static_cast<int>(cx - r); x <= static_cast<int>(cx + r); ++x) {
            if (x < 0 || x >= w || (x - cx) * (x - cx) + (y - cy) * (y - cy) > r * r) continue;
            sum += px[static_cast<size_t>(y) * stride + x], ++n;
        }
    }
    return n > 8 ? static_cast<float>(sum / n) : -1.0f;
}
inline float picture_mean(const uint8_t* px, int w, int h, int stride) {
    double sum = 0;
    int n = 0;
    for (int y = 0; y < h; y += 8)
        for (int x = 0; x < w; x += 8) sum += px[static_cast<size_t>(y) * stride + x], ++n;
    return n ? static_cast<float>(sum / n) : 0;
}
// Palm and past-the-wrist grey of a hand whose MediaPipe joints (21, image pixels: wrist 0, knuckles 5 9 13 17) are
// known in a picture; recorded relative to the picture's mean.
inline void measure_grey(const uint8_t* px, int w, int h, int stride, const float* joints) {
    if (phase() == kOff) return;
    auto J = [&](int j, int c) { return joints[2 * j + c]; };
    const float cx = (J(0, 0) + J(5, 0) + J(9, 0) + J(13, 0) + J(17, 0)) / 5, cy = (J(0, 1) + J(5, 1) + J(9, 1) + J(13, 1) + J(17, 1)) / 5;
    const float dx = J(9, 0) - J(0, 0), dy = J(9, 1) - J(0, 1), len = std::sqrt(dx * dx + dy * dy);
    if (len < 6) return;
    const float r = 0.28f * len;
    const float mean = picture_mean(px, w, h, stride);
    if (mean < 1) return;
    const float skin = disk_mean(px, w, h, stride, cx, cy, r);
    const float past = disk_mean(px, w, h, stride, J(0, 0) - 0.7f * dx, J(0, 1) - 0.7f * dy, r);
    if (skin < 0 || past < 0) return;
    add_grey(skin / mean, past / mean);
}

struct Result {
    bool ok = false;
    std::string why;  // when not ok
    float noise = -1;          // hidden: 99th percentile of the detector's best palm score (the room's "hand-likeness")
    float hand_palm = -1;      // visible: median best palm score with hands in view
    float false_check = -1;    // hidden: 90th percentile of the check on finds that weren't hands (-1: no finds)
    float real_check_p25 = -1, real_check_median = -1;  // visible: check on real hands
    float hand_scale = 0;
    float min_palm = -1;       // the detector threshold for this room
    float skin = -1, past_wrist = -1, false_grey = -1;  // greys (medians), relative to the picture's mean
    int hidden_runs = 0, visible_runs = 0, false_finds = 0, real_checks = 0;
    std::map<std::string, std::vector<ZoneSample>> zones;  // visible phase: where the hands were, per searching camera
    std::map<std::string, std::pair<int, int>> sizes;
};

// The detector's threshold (tracker.conf's default for handpeek is 0.15): just above what the room scores, within 0.10-0.25.
inline Result finish() {
    std::lock_guard<std::mutex> l(state().m);
    State& s = state();
    const PhaseData &hid = s.d[kHidden], &vis = s.d[kVisible];
    Result r;
    r.hidden_runs = static_cast<int>(hid.palm_max.size()), r.visible_runs = static_cast<int>(vis.palm_max.size());
    r.false_finds = static_cast<int>(hid.presence.size()), r.real_checks = static_cast<int>(vis.presence.size());
    r.noise = quantile(hid.palm_max, 0.99f);
    r.hand_palm = quantile(vis.palm_max, 0.5f);
    r.false_check = quantile(hid.presence, 0.9f);
    r.real_check_p25 = quantile(vis.presence, 0.25f);
    r.real_check_median = quantile(vis.presence, 0.5f);
    r.hand_scale = s.hand_scale;
    r.skin = quantile(vis.skin, 0.5f), r.past_wrist = quantile(vis.past_wrist, 0.5f), r.false_grey = quantile(hid.skin, 0.5f);
    r.zones = s.zones, r.sizes = s.sizes;
    if (r.hidden_runs < 30) r.why = "too few detector runs with the hands hidden";
    else if (r.real_checks < 10) r.why = "no hands seen in the second part";
    else r.ok = true;
    if (r.ok) {
        // Stricter than handpeek's 0.15 only when the room really made false finds (a stricter detector also finds a
        // fast, blurred hand later); a room that made none gets a slightly more sensitive one.
        const float t = r.noise + 0.05f;
        if (r.false_finds == 0) r.min_palm = std::clamp(t, 0.10f, 0.15f);
        else r.min_palm = std::clamp(t, 0.15f, 0.25f);  // real hands' palm scores aren't measured (no search runs on a followed hand)
    }
    s.phase = kOff;
    return r;
}

}  // namespace fht::calib
