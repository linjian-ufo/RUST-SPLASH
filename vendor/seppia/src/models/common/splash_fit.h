// Splash Windows. Runtime data exchanged with src/budget.rs via a synchronous C ABI.
#pragma once
#include <cstdint>
namespace seppia {
struct SplashFit {
    float theta[8]{};
    int32_t rows = 8;
    int32_t enabled = 0;
    int32_t min_current = 0; // zero selects lagged row prediction
    float floor = 0.0f;
    float prices[4]{};
};
struct SplashScores {
    float probability[8];
    float cap[8];
    float chance[8];
};
// Seppia v0.8.2 solo Tree-DFlash2 estimates for a 7-token draft.
struct TreeEstimate {
    float exp_tokens_5;
    float exp_tokens_8;
};
struct SplashRound {
    int32_t rows;
    int32_t emitted;
    int32_t sample;
    int32_t parent[8];
    int32_t tokens[8];
    int32_t choices[8];
    SplashScores scores;
    double milliseconds;
};
using SplashObserve = void (*)(void*, const SplashRound*, SplashFit*);
using TreeObserve = void (*)(void*, const SplashRound*, const TreeEstimate*, SplashFit*);
struct SplashBudget {
    SplashObserve observe = nullptr;
    void* opaque = nullptr;
    SplashFit fit;
    TreeObserve observe_tree = nullptr;
    bool active() const noexcept { return fit.enabled && (observe || observe_tree); }
    void record(const SplashRound& round, const TreeEstimate& estimate = {}) {
        if (observe_tree) observe_tree(opaque, &round, &estimate, &fit);
        else if (observe) observe(opaque, &round, &fit);
    }
};
#ifndef __CUDACC__
inline thread_local SplashBudget splash_budget{};
#endif
}

