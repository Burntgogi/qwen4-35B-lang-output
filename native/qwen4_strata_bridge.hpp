#pragma once
// Real Strata 0.1.75.1 - 0.1.77 runtime bridge for run(), pl_finish(), CH_TOOL channel separation,
// and STRATA_FOLLOW pre-KV commit barrier.
#include "qwen4_policy.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4::strata_bridge {

using namespace qwen4::policy;

enum Channel : uint8_t {
    CHAN_VIS = 0,
    CHAN_TOOL = 1,
};

struct ToolTokens {
    uint32_t open_id = UINT32_MAX;
    uint32_t close_id = UINT32_MAX;

    inline bool enabled() const noexcept {
        return open_id != UINT32_MAX && close_id != UINT32_MAX && open_id != close_id;
    }
};

struct RequestTelemetry {
    uint64_t rows = 0;
    uint64_t fast_greedy_rows = 0;
    uint64_t gpu_masked_rows = 0;
    uint64_t tool_rows = 0;
};

struct ActiveWindow {
    const CompiledPolicy* policy = nullptr;
    std::vector<uint16_t> states;
    std::vector<Channel> chans;
    std::vector<uint32_t> remaining;
    float mthr_delta = 0.0f;
    float mthr_margin = 0.5f;
    const std::vector<uint32_t>* extra_allow = nullptr;  // sorted unique root-allowed token IDs (<think>, <tool_call>, preserve)
    uint64_t policy_cache_key = 0;
    RequestTelemetry* telemetry = nullptr;
    ToolTokens tool{};
};

inline uint64_t compute_policy_cache_key(const CompiledPolicy* pol, const std::vector<uint32_t>* extra_allow) noexcept {
    uint64_t h = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(pol);
    h *= 1099511628211ULL;
    if (extra_allow) {
        for (uint32_t t : *extra_allow) {
            h ^= uint64_t(t) + 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
    }
    return h ? h : 1ULL;
}

inline void parse_lang_allow(const std::string& csv, uint32_t vocab_size, std::vector<uint32_t>& out) {
    out.clear();
    size_t pos = 0;
    while (pos < csv.size() && out.size() < 64) {
        size_t comma = csv.find(',', pos);
        std::string part = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!part.empty()) {
            char* endp = nullptr;
            unsigned long val = std::strtoul(part.c_str(), &endp, 10);
            if (endp != part.c_str() && *endp == '\0' && val < vocab_size)
                out.push_back(uint32_t(val));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

inline bool parse_lang_tool(const std::string& csv, uint32_t vocab_size, ToolTokens& out) noexcept {
    out = ToolTokens{};
    size_t comma = csv.find(',');
    if (comma == std::string::npos || csv.find(',', comma + 1) != std::string::npos) return false;
    std::string a = csv.substr(0, comma);
    std::string b = csv.substr(comma + 1);
    if (a.empty() || b.empty()) return false;
    char* e1 = nullptr;
    char* e2 = nullptr;
    unsigned long v1 = std::strtoul(a.c_str(), &e1, 10);
    unsigned long v2 = std::strtoul(b.c_str(), &e2, 10);
    if (e1 == a.c_str() || *e1 != '\0' || e2 == b.c_str() || *e2 != '\0') return false;
    if (v1 >= vocab_size || v2 >= vocab_size || v1 == v2) return false;
    out.open_id = uint32_t(v1);
    out.close_id = uint32_t(v2);
    return true;
}

inline bool is_extra_allowed(const std::vector<uint32_t>* extra_allow, uint32_t tok) noexcept {
    return extra_allow && !extra_allow->empty() &&
           std::binary_search(extra_allow->begin(), extra_allow->end(), tok);
}

// Single source of truth for CH_TOOL token admissibility:
// - Never permits EOS (an unclosed <tool_call> falls back to visible text in serving parsers).
// - Never permits nested <tool_call> opener.
// - On final remaining budget token (rem_after == 0), ONLY permits </tool_call> closer.
// - Otherwise permits </tool_call> and all normal/byte text tokens (every script, e.g. Han/Kana/Cyrl in edits/paths).
inline bool is_tool_token_allowed(
    const CompiledPolicy& pol, const ToolTokens& tool, uint32_t tok, uint32_t rem_after) noexcept
{
    if (!tool.enabled() || tok >= pol.vocab_size || pol.is_eos_flag[tok]) return false;
    if (tok == tool.close_id) return true;
    if (rem_after == 0u) return false;
    if (tok == tool.open_id) return false;
    return (pol.tok_types[tok] == 1 || pol.tok_types[tok] == 6) &&
           (pol.tok_offsets[tok + 1] > pol.tok_offsets[tok]);
}

inline const std::vector<uint32_t>& get_tool_full_mask_u32(
    const CompiledPolicy& pol, const ToolTokens& tool)
{
    uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    key = (key ^ uint64_t(tool.open_id)) * 1099511628211ULL;
    key = (key ^ uint64_t(tool.close_id)) * 1099511628211ULL;
    static std::unordered_map<uint64_t, std::vector<uint32_t>> cache;
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() > 32) cache.clear();
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    std::vector<uint64_t> tmp64(words64, 0ULL);
    for (uint32_t t = 0; t < pol.vocab_size; ++t) {
        if (is_tool_token_allowed(pol, tool, t, 1u))
            tmp64[t >> 6] |= 1ULL << (t & 63u);
    }
    std::vector<uint32_t> mask(words32, 0u);
    std::memcpy(mask.data(), tmp64.data(), words32 * sizeof(uint32_t));
    auto [it, _] = cache.emplace(key, std::move(mask));
    return it->second;
}

inline thread_local const ActiveWindow* active_window = nullptr;

class WindowScope {
public:
    explicit WindowScope(const ActiveWindow* w) noexcept : prev_(active_window) { active_window = w; }
    ~WindowScope() noexcept { active_window = prev_; }
    WindowScope(const WindowScope&) = delete;
    WindowScope& operator=(const WindowScope&) = delete;
private:
    const ActiveWindow* prev_;
};

inline CompiledPolicy load_policy_file(const char* path, uint32_t expected_vocab) {
    if (!path || !*path) throw std::runtime_error("STRATA_Q4LP_TABLE is missing");
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open STRATA_Q4LP_TABLE");
    auto sz = f.tellg();
    if (sz <= 0) throw std::runtime_error("empty STRATA_Q4LP_TABLE");
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) throw std::runtime_error("failed reading STRATA_Q4LP_TABLE");
    CompiledPolicy p = CompiledPolicy::deserialize(buf.data(), buf.size());
    if (p.vocab_size != expected_vocab) throw std::runtime_error("STRATA_Q4LP_TABLE vocab mismatch");
    return p;
}

inline const CompiledPolicy* load_profile_cached(const std::string& profile, uint32_t expected_vocab, std::string& err) {
    static std::unordered_map<std::string, CompiledPolicy> cache;
    if (auto it = cache.find(profile); it != cache.end()) return &it->second;
    std::string path;
    if (const char* dir = std::getenv("STRATA_Q4LP_DIR"); dir && *dir) {
        for (char c : profile) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) {
                err = "invalid lang_profile name";
                return nullptr;
            }
        }
        path = std::string(dir) + "/" + profile + ".q4lp";
    } else if (const char* dir2 = std::getenv("STRATA_LANG_POLICY_DIR"); dir2 && *dir2) {
        for (char c : profile) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) {
                err = "invalid lang_profile name";
                return nullptr;
            }
        }
        path = std::string(dir2) + "/" + profile + ".q4lp";
    } else if (const char* single = std::getenv("STRATA_Q4LP_TABLE"); single && *single) {
        path = single;
    } else {
        err = "STRATA_Q4LP_DIR / STRATA_Q4LP_TABLE not configured";
        return nullptr;
    }
    try {
        auto [it, _] = cache.emplace(profile, load_policy_file(path.c_str(), expected_vocab));
        return &it->second;
    } catch (const std::exception& ex) {
        err = ex.what();
        return nullptr;
    }
}

// Unified channel + DFA transition used identically by preview_window and commit_barrier.
inline bool step_channel_state(
    const CompiledPolicy& pol, const ToolTokens& tool, const std::vector<uint32_t>* extra_allow,
    uint16_t cur_st, Channel cur_ch, uint32_t tok, uint32_t rem_after,
    uint16_t& next_st, Channel& next_ch) noexcept
{
    if (tok >= pol.vocab_size) return false;
    if (cur_ch == CHAN_TOOL) {
        if (!is_tool_token_allowed(pol, tool, tok, rem_after)) return false;
        next_st = 0;
        next_ch = (tok == tool.close_id) ? CHAN_VIS : CHAN_TOOL;
        return true;
    }
    if (pol.is_eos_flag[tok]) {
        if (cur_st >= pol.dfa.num_roots) return false;
        next_st = cur_st;
        next_ch = CHAN_VIS;
        return true;
    }
    if (tool.enabled() && tok == tool.open_id) {
        if (cur_st >= pol.dfa.num_roots || rem_after == 0u) return false;
        next_st = 0;
        next_ch = CHAN_TOOL;
        return true;
    }
    if (cur_st < pol.dfa.num_roots && is_extra_allowed(extra_allow, tok)) {
        next_st = 0;
        next_ch = CHAN_VIS;
        return true;
    }
    if (!pol.is_allowed(cur_st, tok, rem_after)) return false;
    uint16_t nxt = pol.advance_token(cur_st, tok);
    if (nxt == INVALID_STATE || pol.closing_distance[nxt] > rem_after) return false;
    next_st = nxt;
    next_ch = CHAN_VIS;
    return true;
}

inline ActiveWindow preview_window(
    const CompiledPolicy& pol, uint16_t committed_state, Channel committed_chan,
    const int32_t* draft_tokens, int T, bool merged, int64_t produced_n, int64_t max_new,
    float mthr_delta = 0.0f, const std::vector<uint32_t>* extra_allow = nullptr,
    float mthr_margin = 0.5f, RequestTelemetry* telemetry = nullptr, ToolTokens tool = {})
{
    ActiveWindow w{&pol, {}, {}, {}, mthr_delta, mthr_margin, extra_allow,
                   compute_policy_cache_key(&pol, extra_allow), telemetry, tool};
    w.states.reserve(size_t(T));
    w.chans.reserve(size_t(T));
    w.remaining.reserve(size_t(T));
    uint16_t hyp_st = committed_state;
    Channel hyp_ch = tool.enabled() ? committed_chan : CHAN_VIS;
    bool hyp_valid = true;
    for (int row = 0; row < T; ++row) {
        if (row != 0 && !merged) {
            int32_t tok = draft_tokens[row];
            int64_t rem_prev_i = max_new - produced_n - (row - 1) - 1;
            uint32_t rem_prev = rem_prev_i > 0 ? uint32_t(rem_prev_i) : 0u;
            if (!hyp_valid || tok < 0 || uint32_t(tok) >= pol.vocab_size || pol.is_eos_flag[uint32_t(tok)]) {
                hyp_valid = false;
            } else {
                uint16_t nst = 0;
                Channel nch = CHAN_VIS;
                if (step_channel_state(pol, tool, extra_allow, hyp_st, hyp_ch, uint32_t(tok), rem_prev, nst, nch)) {
                    hyp_st = nst;
                    hyp_ch = nch;
                } else {
                    hyp_valid = false;
                }
            }
        }
        uint16_t eff_st = hyp_valid ? hyp_st : 0;
        Channel eff_ch = hyp_valid ? hyp_ch : CHAN_VIS;
        int64_t rem = max_new - produced_n - (merged ? 0 : row) - 1;
        w.states.push_back(eff_st);
        w.chans.push_back(eff_ch);
        w.remaining.push_back(rem > 0 ? uint32_t(rem) : 0u);
    }
    return w;
}

// Backward-compatible overload (defaults to CHAN_VIS, no CH_TOOL).
inline ActiveWindow preview_window(
    const CompiledPolicy& pol, uint16_t committed_state, const int32_t* draft_tokens,
    int T, bool merged, int64_t produced_n, int64_t max_new, float mthr_delta = 0.0f,
    const std::vector<uint32_t>* extra_allow = nullptr, float mthr_margin = 0.5f,
    RequestTelemetry* telemetry = nullptr)
{
    return preview_window(pol, committed_state, CHAN_VIS, draft_tokens, T, merged, produced_n, max_new,
                          mthr_delta, extra_allow, mthr_margin, telemetry, ToolTokens{});
}

// One-time L2-resident root bitsets [num_roots * (bit_words*2)] for rem >= 4 (99.9% of VIS decode steps -> 0 bytes PCIe!).
inline const std::vector<uint32_t>& get_root_full_masks_u32(
    const CompiledPolicy& pol, const std::vector<uint32_t>* extra_allow = nullptr)
{
    const uint64_t key = compute_policy_cache_key(&pol, extra_allow);
    static std::unordered_map<uint64_t, std::vector<uint32_t>> cache;
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() > 64) cache.clear();
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    const uint32_t nroots = std::min<uint32_t>(pol.dfa.num_roots, 4u);
    std::vector<uint32_t> masks(nroots * words32, 0u);
    std::vector<uint64_t> tmp64(words64);
    for (uint32_t r = 0; r < nroots; ++r) {
        pol.fill_valid_bitset(uint16_t(r), 16u, tmp64.data());
        if (extra_allow) {
            for (uint32_t tok : *extra_allow)
                if (tok < pol.vocab_size) tmp64[tok >> 6] |= 1ULL << (tok & 63u);
        }
        std::memcpy(masks.data() + size_t(r) * words32, tmp64.data(), words32 * sizeof(uint32_t));
    }
    auto [it, _] = cache.emplace(key, std::move(masks));
    return it->second;
}

// Zero-PCIe VIS slot selector + shared scratch TOOL mask (rem >= 1 shares 1 scratch slot across all TOOL rows!).
inline void prepare_window_slots(
    const ActiveWindow& w, int (&row_slots)[16],
    std::vector<uint32_t>& custom_u32, int& n_custom, uint16_t& no_mthr_mask)
{
    const CompiledPolicy& pol = *w.policy;
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    const uint32_t nroots = std::min<uint32_t>(pol.dfa.num_roots, 4u);
    n_custom = 0;
    no_mthr_mask = 0u;
    custom_u32.clear();
    std::vector<uint64_t> tmp64;
    int shared_tool_slot = -1;
    const size_t n = std::min<size_t>(w.states.size(), 16);
    for (size_t row = 0; row < n; ++row) {
        const Channel ch = (row < w.chans.size()) ? w.chans[row] : CHAN_VIS;
        const uint16_t st = w.states[row];
        const uint32_t rem = w.remaining[row];
        if (ch == CHAN_TOOL && w.tool.enabled()) {
            no_mthr_mask |= uint16_t(1u << row);
            if (rem > 0u) {
                if (shared_tool_slot < 0) {
                    const auto& tmask = get_tool_full_mask_u32(pol, w.tool);
                    const size_t off = custom_u32.size();
                    custom_u32.resize(off + words32);
                    std::memcpy(custom_u32.data() + off, tmask.data(), words32 * sizeof(uint32_t));
                    shared_tool_slot = 4 + n_custom++;
                }
                row_slots[row] = shared_tool_slot;
            } else {
                // Final budget token inside TOOL: ONLY </tool_call> is permitted!
                const size_t off = custom_u32.size();
                custom_u32.resize(off + words32, 0u);
                const uint32_t cid = w.tool.close_id;
                if (cid < pol.vocab_size)
                    custom_u32[off + (cid >> 5)] |= 1u << (cid & 31u);
                row_slots[row] = 4 + n_custom++;
            }
        } else if (st < nroots && rem >= 4u) {
            row_slots[row] = int(st);
        } else {
            if (tmp64.empty()) tmp64.resize(words64);
            pol.fill_valid_bitset(st, rem, tmp64.data());
            if (st < nroots && w.extra_allow) {
                for (uint32_t tok : *w.extra_allow) {
                    if (tok >= pol.vocab_size) continue;
                    // On final budget token (rem == 0), forbid opening a new <tool_call> that cannot be closed!
                    if (rem == 0u && w.tool.enabled() && tok == w.tool.open_id) continue;
                    tmp64[tok >> 6] |= 1ULL << (tok & 63u);
                }
            }
            const size_t off = custom_u32.size();
            custom_u32.resize(off + words32);
            std::memcpy(custom_u32.data() + off, tmp64.data(), words32 * sizeof(uint32_t));
            row_slots[row] = 4 + n_custom++;
        }
    }
}

// Backward-compatible 4-arg overload.
inline void prepare_window_slots(
    const ActiveWindow& w, int (&row_slots)[16],
    std::vector<uint32_t>& custom_u32, int& n_custom)
{
    uint16_t ignored = 0u;
    prepare_window_slots(w, row_slots, custom_u32, n_custom, ignored);
}

// Theorem 4 (Greedy Optimistic Fast-Path): mathematically identical to GPU mask + MTHR across VIS & TOOL rows.
inline bool greedy_fast_path_all_valid(const ActiveWindow& w, const volatile int32_t* h_out, int T) noexcept {
    if (!w.policy || !h_out || T <= 0 || T > 16 || size_t(T) != w.states.size()) return false;
    const CompiledPolicy& pol = *w.policy;
    for (int row = 0; row < T; ++row) {
        const int32_t tok = h_out[row];
        if (tok < 0 || uint32_t(tok) >= pol.vocab_size) return false;
        const uint32_t utok = uint32_t(tok);
        const Channel ch = (size_t(row) < w.chans.size()) ? w.chans[size_t(row)] : CHAN_VIS;
        const uint16_t st = w.states[size_t(row)];
        const uint32_t rem = w.remaining[size_t(row)];
        if (ch == CHAN_TOOL && w.tool.enabled()) {
            if (!is_tool_token_allowed(pol, w.tool, utok, rem)) return false;
            continue;
        }
        if (w.tool.enabled() && utok == w.tool.open_id) {
            if (st >= pol.dfa.num_roots || rem == 0u) return false;
            continue;
        }
        if (st < pol.dfa.num_roots && is_extra_allowed(w.extra_allow, utok)) continue;
        if (!pol.is_allowed(st, utok, rem)) return false;
    }
    return true;
}

inline Status mask_and_sample_greedy_window(
    const ActiveWindow& w, const float* logits, int T, int32_t* out_tokens) noexcept
{
    if (!w.policy || !logits || !out_tokens || T <= 0 || T > 16 || size_t(T) != w.states.size())
        return STATUS_INVALID_STATE;
    const uint32_t V = w.policy->vocab_size;
    for (int row = 0; row < T; ++row) {
        const Channel ch = (size_t(row) < w.chans.size()) ? w.chans[size_t(row)] : CHAN_VIS;
        const float* row_logits = logits + size_t(row) * V;
        if (ch == CHAN_TOOL && w.tool.enabled()) {
            const uint32_t rem = w.remaining[size_t(row)];
            float bv = -std::numeric_limits<float>::infinity();
            uint32_t bt = V;
            for (uint32_t t = 0; t < V; ++t) {
                if (!is_tool_token_allowed(*w.policy, w.tool, t, rem)) continue;
                float v = row_logits[t];
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                    out_tokens[row] = -2;
                    return STATUS_NON_FINITE;
                }
                if (!std::isinf(v) && (bt == V || v > bv || (v == bv && t < bt))) {
                    bv = v;
                    bt = t;
                }
            }
            if (bt >= V) {
                out_tokens[row] = -1;
                return STATUS_EMPTY_SUPPORT;
            }
            out_tokens[row] = int32_t(bt);
            continue;
        }
        int32_t tok = -1;
        Status st = (w.mthr_delta > 0.0f)
            ? w.policy->sample_greedy_mthr(row_logits, w.states[size_t(row)], w.remaining[size_t(row)], w.mthr_delta, &tok, nullptr)
            : w.policy->sample_greedy(row_logits, w.states[size_t(row)], w.remaining[size_t(row)], &tok);
        if (st != STATUS_OK) {
            out_tokens[row] = (st == STATUS_NON_FINITE) ? -2 : -1;
            return st;
        }
        out_tokens[row] = tok;
    }
    return STATUS_OK;
}

inline Status commit_barrier(
    const CompiledPolicy& pol, uint16_t& io_state, Channel& io_chan, const int32_t* outp, int count,
    int64_t produced_n, int64_t max_new, int64_t& io_partial_pieces,
    const std::vector<uint32_t>* extra_allow = nullptr, ToolTokens tool = {}) noexcept
{
    if (count <= 0 || max_new <= produced_n) return STATUS_BUDGET_EXCEEDED;
    uint32_t rem_before = uint32_t(std::min<int64_t>(max_new - produced_n, 0x7FFFFFFFLL));
    if (!tool.enabled() && (!extra_allow || extra_allow->empty())) {
        if (io_chan != CHAN_VIS) return STATUS_REJECTED_COMMIT;
        return pol.commit_tokens(io_state, outp, count, rem_before, io_partial_pieces);
    }
    if (!outp || uint32_t(count) > rem_before || io_state >= pol.dfa.num_states) return STATUS_REJECTED_COMMIT;
    uint16_t st = io_state;
    Channel ch = tool.enabled() ? io_chan : CHAN_VIS;
    int64_t parts = io_partial_pieces;
    for (int i = 0; i < count; ++i) {
        if (outp[i] < 0) return STATUS_REJECTED_COMMIT;
        uint32_t tok = uint32_t(outp[i]);
        if (tok >= pol.vocab_size) return STATUS_REJECTED_COMMIT;
        uint32_t rem_after = rem_before - uint32_t(i) - 1u;
        if (pol.is_eos_flag[tok]) {
            // EOS forbidden inside CHAN_TOOL or mid-UTF-8 scalar or with trailing tokens!
            if (ch != CHAN_VIS || st >= pol.dfa.num_roots || i + 1 != count) return STATUS_REJECTED_COMMIT;
            io_state = st;
            io_chan = ch;
            io_partial_pieces = parts;
            return STATUS_OK;
        }
        uint16_t nst = 0;
        Channel nch = CHAN_VIS;
        if (!step_channel_state(pol, tool, extra_allow, st, ch, tok, rem_after, nst, nch))
            return STATUS_REJECTED_COMMIT;
        if (nch == CHAN_VIS && nst >= pol.dfa.num_roots) ++parts;
        st = nst;
        ch = nch;
    }
    io_state = st;
    io_chan = ch;
    io_partial_pieces = parts;
    return STATUS_OK;
}

// Backward-compatible overload (CHAN_VIS, no CH_TOOL).
inline Status commit_barrier(
    const CompiledPolicy& pol, uint16_t& io_state, const int32_t* outp, int count,
    int64_t produced_n, int64_t max_new, int64_t& io_partial_pieces,
    const std::vector<uint32_t>* extra_allow = nullptr) noexcept
{
    Channel ch = CHAN_VIS;
    return commit_barrier(pol, io_state, ch, outp, count, produced_n, max_new, io_partial_pieces, extra_allow, ToolTokens{});
}

}  // namespace qwen4::strata_bridge
