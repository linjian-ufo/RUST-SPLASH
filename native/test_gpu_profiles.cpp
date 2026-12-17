// Host-only checks. Synthetic device facts exercise Seppia's real dispatch
// logic, but cannot establish model fit, performance or hardware support.
#include "seppia/gpu.h"

#include <iterator>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace gpu = seppia::gpu;
namespace draft = seppia::draft;
namespace kv = seppia::kv;
namespace weights = seppia::weights;

struct Device {
    int sm, sms, gib;
    bool clusters = false, block_scaled = false;
};

static void verify(Device d, bool multimedia) {
    gpu::Facts f{};
    f.cc_major = d.sm / 10;
    f.cc_minor = d.sm % 10;
    f.sms = d.sms;
    f.vram_bytes = std::uint64_t(d.gib) << 30;
    f.has_fp8 = d.sm >= 89;
    f.has_pdl = d.sm >= 90;
    f.has_clusters = d.clusters;
    f.has_block_scaled_mma = d.block_scaled;

    // Mirror the bridge's explicit options for small text and vision profiles.
    gpu::Overrides o{};
    o.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, multimedia ? 524288 : 8192};
    o.kv = kv::Format::int8;
    o.is_embed_host = true;
    o.has_vision = multimedia;
    o.drafter = multimedia ? draft::Kind::dflash2 : draft::Kind::none;
    if (!multimedia) o.prefill_chunk_tokens = 512;
    const auto p = gpu::pick(f, gpu::Preset::auto_pick, o);
    const auto& paths = p.precision.paths;
    if (!gpu::is_supported(paths, f) || !gpu::is_supported(p.precision.kv, f) ||
        !gpu::is_supported(p.precision.vision, f) ||
        (!f.has_fp8 && p.precision.dense == weights::DenseFormat::fp8) ||
        (paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a) != d.block_scaled ||
        (paths.attn == gpu::AttnPath::cluster_reduce) != d.clusters ||
        (paths.pdl == gpu::PdlMode::on) != f.has_pdl) {
        throw std::runtime_error("Incorrect compute or precision path");
    }
    if (p.ctx != *o.ctx || p.precision.kv != *o.kv || p.drafter != *o.drafter ||
        p.has_vision != multimedia || !p.is_embed_host ||
        (!multimedia && p.prefill_chunk_tokens != 512)) {
        throw std::runtime_error("Profile changed explicit runtime settings");
    }
    if (!d.block_scaled) {
        o.paths.moe_mma = gpu::MoeMmaPath::block_scaled_120a;
        try {
            (void)gpu::pick(f, gpu::Preset::auto_pick, o);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Unsupported block-scaled MMA override was accepted");
    }
}

int main() {
    constexpr Device devices[] = {
        {80, 108, 80}, {86, 28, 8}, {86, 28, 12}, {86, 82, 24},
        {89, 24, 8}, {89, 128, 24}, {89, 114, 48},
        {90, 132, 80, true}, {100, 148, 180, true},
        {120, 48, 16, false, true}, {120, 170, 32, false, true},
        {120, 170, 32, false, false}, {120, 188, 96, false, true},
    };
    for (auto d : devices) {
        try {
            verify(d, false);
            verify(d, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Synthetic sm_%d %d GiB: %s\n", d.sm, d.gib, e.what());
            return 1;
        }
    }
    std::printf("GPU dispatch: %zu synthetic profiles, text and vision checks passed\n",
                std::size(devices));
}
