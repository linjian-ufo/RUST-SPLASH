// CPU oracle for Tree-DFlash2. Zero codebooks isolate the unary logits, with
// the winning candidate deliberately in the second half of a 32-wide list.
// Included by test_ple.cpp to share its checked, mapped CUDA allocations.
#include <set>
namespace tree_test {
namespace df = seppia::dflash2;
using Path = std::vector<int>;
using Paths = std::set<Path>;

inline void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

inline int run() {
    constexpr int rank = 128, slots = 15, stride = 32, vocab = 1 + slots * stride;
    Mapped<__nv_bfloat16> book(vocab * rank), hidden(slots * rank);
    Mapped<int32_t> ids(slots * stride);
    Mapped<float> logits(slots * stride);
    Mapped<df::DeviceParams> params(1);
    std::memset(book.host, 0, vocab * rank * sizeof(*book.host));
    std::memset(hidden.host, 0, slots * rank * sizeof(*hidden.host));
    seppia::weights::Dense w{};
    w.rows = vocab;
    w.cols = rank;
    w.data = book.device;
    w.format = seppia::weights::DenseFormat::bf16;
    int cases = 0;
    for (int top_k : {7, 16, 32}) {
        for (float temp : {0.0f, 0.48f}) {
            const double raw = temp == 0.f ? 1. : temp;
            const float tree_temp = temp == 0.f ? 1.25f : 1.60f;
            for (int s = 0; s < slots; ++s) {
                for (int c = 0; c < top_k; ++c) {
                    const int i = s * top_k + c;
                    ids.host[i] = 1 + s * stride + c;
                    logits.host[i] = c == top_k - 1 ? 0.f :
                                     c == 0 ? -0.41f - 0.18f * s : -3.5f - 0.32f * c;
                }
            }
            const auto probability = [&](int s, int c, double t) {
                double total = 0.;
                for (int j = 0; j < top_k; ++j) total += std::exp(logits.host[s * top_k + j] / t);
                return std::exp(logits.host[s * top_k + c] / t) / total;
            };
            // Best-first expansion uses the tree temperature. The expected
            // number of emitted tokens uses a separate untempered path sum.
            Paths prefix[2];
            double expected[2]{};
            Path path[8];
            double rank_p[8]{1.}, raw_p[8]{1.};
            int taken[8]{};
            for (int i = 1; i < 8; ++i) {
                double best = -1.;
                int parent = -1;
                for (int j = 0; j < i; ++j) {
                    if (taken[j] == 4) continue;
                    const int c = taken[j] ? taken[j] - 1 : top_k - 1;
                    const double score = rank_p[j] * 0.95 * probability(int(path[j].size()), c, tree_temp);
                    if (score > best) { best = score; parent = j; }
                }
                const int s = int(path[parent].size());
                const int col = taken[parent] ? taken[parent] - 1 : top_k - 1;
                ++taken[parent];
                path[i] = path[parent];
                path[i].push_back(ids.host[s * top_k + col]);
                rank_p[i] = best;
                raw_p[i] = raw_p[parent] * probability(s, col, raw);
            }
            for (int i = 0; i < 8; ++i) {
                if (i < 5) { prefix[0].insert(path[i]); expected[0] += raw_p[i]; }
                prefix[1].insert(path[i]);
                expected[1] += raw_p[i];
            }
            for (int rows : {5, 8}) {
                auto& p = *params.host;
                p = {};
                p.temperature = temp;
                p.tree_temp = tree_temp;
                p.tree_depth_decay = 0.95f;
                p.tree_max_width = 4;
                p.suffix_hint.fit.enabled = 1;
                p.suffix_hint.fit.rows = rows;
                p.suffix_hint.seppia_tree = 1;
                df::kernels::selector_tree(ids.device, logits.device, hidden.device, w, w, params.device,
                                           top_k == 32 ? slots : 7, top_k, rank, 0.f, nullptr);
                check(cudaDeviceSynchronize());
                const auto& t = p.trace.tree;
                const auto& e = p.trace.estimate;
                require(t.num_nodes == rows && p.draft_count == rows - 1, "Tree-DFlash2: row count");
                require(t.parent[0] == -1 && !t.depth[0] && !t.tokens[0] && t.attn_mask[0] == 1,
                        "Tree-DFlash2: root");
                require(std::abs(e.exp_tokens_5 - expected[0]) < 0.00002 &&
                        std::abs(e.exp_tokens_8 - expected[1]) < 0.00002, "Tree-DFlash2: path sum");
                Path got[8];
                uint8_t child[8]{};
                for (int i = 1; i < rows; ++i) {
                    const int u = t.parent[i];
                    require(u >= 0 && u < i && t.depth[i] == t.depth[u] + 1, "Tree-DFlash2: edge");
                    require(t.attn_mask[i] == (t.attn_mask[u] | (1u << i)), "Tree-DFlash2: attention");
                    require(t.gdn_anc[i][2] == u && t.tokens[i] == p.draft_tokens[i - 1],
                            "Tree-DFlash2: token ancestry");
                    if (u != i - 1) {
                        require(t.load_slot[i] >= 0 && t.load_slot[i] < seppia::kernels::k_max_tree_stack &&
                                t.load_slot[i] == t.save_slot[u], "Tree-DFlash2: restore slot");
                    }
                    got[i] = got[u];
                    got[i].push_back(t.tokens[i]);
                    child[u] |= uint8_t(1u << i);
                }
                require(Paths(got, got + rows) == prefix[rows == 8], "Tree-DFlash2: DFS paths");
                require(std::equal(child, child + rows, t.child_mask), "Tree-DFlash2: child mask");
                ++cases;
            }
        }
    }
    std::printf("Tree-DFlash2: %d CPU/CUDA matches (5/8 rows, top-k 7/16/32, greedy and sampled)\n", cases);
    return 0;
}
} // namespace tree_test
