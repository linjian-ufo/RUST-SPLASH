#pragma once
#include <array>
#include <cstdint>
#include <string_view>
namespace seppia::models::qwen4 {
struct TreeStats {
    unsigned rounds = 0;
    unsigned branching = 0;
    unsigned accepted = 0;
    unsigned replays = 0;
    unsigned captures = 0;
    unsigned eager = 0;
    std::array<unsigned, 9> histogram{};
    const char* fallback = nullptr;
};
enum UltraPath : unsigned {
    joint_draft = 1, mapped_verify = 2, repeated_prefill = 4, frame_reuse = 8
};

struct SplashPolicy {
    unsigned ultra = 0;
    int chunk = 0;
    unsigned long long joint_hits = 0, joint_captures = 0, joint_fallbacks = 0;
    unsigned long long mapped_rounds = 0;
    unsigned long long prompt_hits = 0, prompt_captures = 0, prompt_fallbacks = 0;
    unsigned long long image_hits = 0, image_misses = 0, image_bytes = 0;
    bool enabled(UltraPath path) const noexcept { return (ultra & path) != 0; }
    bool nb_checkpoint = false;
    bool mapped_ple = true;
    bool tree = true;
    bool seppia_tree = false;
    bool tree_ready = false;
    bool offloaded = false;
    const char* unavailable = "no_draft";
    int block_size = 0;
    int selector_top_k = 0;
    int draft_tokens = 0;
    std::string_view draft_format;
    TreeStats last_tree;
    bool mapped = false;
    bool compact_draft = true;
    int compact_rows = 0;
    unsigned long long compact_passes = 0;
    float tree_temperature = 1.25f;
    float depth_decay = 0.95f;
    int width = 4;
};
inline thread_local SplashPolicy splash_policy{};
}
