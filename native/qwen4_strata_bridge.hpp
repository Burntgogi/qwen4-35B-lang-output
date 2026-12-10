#pragma once
// Real Strata 0.1.75.1 - 0.1.77 runtime bridge for run(), pl_finish(),
// CH_TOOL + CHAN_THINK channel separation, thread-safe shared-ownership caches,
// and STRATA_FOLLOW pre-KV commit barrier.
#include "qwen4_policy.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4::strata_bridge {

using namespace qwen4::policy;

enum Channel : uint8_t {
    CHAN_VIS   = 0,
    CHAN_TOOL  = 1,
    CHAN_THINK = 2,
};

// RFC 3629 strict UTF-8 byte-completion DFA (states 0..7; 0 = scalar boundary, 0xFF = invalid).
constexpr uint8_t UTF8_ST_ROOT    = 0;
constexpr uint8_t UTF8_ST_INVALID = 0xFFu;

inline uint8_t utf8_step_byte(uint8_t st, uint8_t b) noexcept {
    switch (st) {
        case 0:
            if (b < 0x80u) return 0;
            if (b >= 0xC2u && b <= 0xDFu) return 1;
            if (b == 0xE0u) return 4;
            if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) return 2;
            if (b == 0xEDu) return 5;
            if (b == 0xF0u) return 6;
            if (b >= 0xF1u && b <= 0xF3u) return 3;
            if (b == 0xF4u) return 7;
            return UTF8_ST_INVALID;
        case 1: return (b >= 0x80u && b <= 0xBFu) ? 0 : UTF8_ST_INVALID;
        case 2: return (b >= 0x80u && b <= 0xBFu) ? 1 : UTF8_ST_INVALID;
        case 3: return (b >= 0x80u && b <= 0xBFu) ? 2 : UTF8_ST_INVALID;
        case 4: return (b >= 0xA0u && b <= 0xBFu) ? 1 : UTF8_ST_INVALID;
        case 5: return (b >= 0x80u && b <= 0x9Fu) ? 1 : UTF8_ST_INVALID;
        case 6: return (b >= 0x90u && b <= 0xBFu) ? 2 : UTF8_ST_INVALID;
        case 7: return (b >= 0x80u && b <= 0x8Fu) ? 2 : UTF8_ST_INVALID;
        default: return UTF8_ST_INVALID;
    }
}

inline uint8_t utf8_step_bytes(uint8_t st, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0; i < len && st != UTF8_ST_INVALID; ++i)
        st = utf8_step_byte(st, data[i]);
    return st;
}

struct ToolTokens {
    uint32_t open_id  = UINT32_MAX;
    uint32_t close_id = UINT32_MAX;

    inline bool enabled() const noexcept {
        return open_id != UINT32_MAX && close_id != UINT32_MAX && open_id != close_id;
    }
};

struct ThinkConfig {
    ToolTokens tokens{};
    uint32_t   min_vis_reserve = 0;     // R_min: visible tokens reserved after </think>
    bool       allow_tool      = false; // template allows <tool_call> inside <think>
    bool       allow_eos       = false; // template allows EOS inside <think> once visible obligation is met

    inline bool enabled() const noexcept { return tokens.enabled(); }
};

struct ChannelState {
    uint16_t dfa_state        = 0;
    Channel  chan             = CHAN_VIS;
    Channel  tool_return_chan = CHAN_VIS;
    uint8_t  think_utf8_state = UTF8_ST_ROOT;
    bool     vis_emitted      = false;
};

struct RequestTelemetry {
    uint64_t rows             = 0;
    uint64_t fast_greedy_rows = 0;
    uint64_t gpu_masked_rows  = 0;
    uint64_t tool_rows        = 0;
    uint64_t think_rows       = 0;
};

struct ThinkUtf8Edge {
    uint32_t tok;
    uint8_t  next_st;
    uint16_t close_cost;
};

struct ThinkUtf8Tables {
    std::array<uint16_t, 8> min_close_tokens{};
    std::vector<uint64_t>   root_complete_bits;
    std::vector<ThinkUtf8Edge> root_partial_edges;
    std::array<std::vector<ThinkUtf8Edge>, 8> mid_edges;
};

struct ActiveWindow {
    const CompiledPolicy* policy = nullptr;
    std::vector<uint16_t> states;
    std::vector<Channel>  chans;
    std::vector<Channel>  tool_return_chans;
    std::vector<uint8_t>  think_utf8_states;
    std::vector<uint8_t>  vis_emitted_flags;
    std::vector<uint32_t> remaining;
    float mthr_delta  = 0.0f;
    float mthr_margin = 0.5f;
    const std::vector<uint32_t>* extra_allow = nullptr;  // sorted unique root-allowed token IDs
    uint64_t policy_cache_key = 0;
    RequestTelemetry* telemetry = nullptr;
    ToolTokens  tool{};
    ThinkConfig think{};
    std::shared_ptr<const ThinkUtf8Tables> think_tables;
    uint16_t*   bad_rows_mask = nullptr;  // populated by verify::run/pl_finish BEFORE STRATA_FOLLOW overrides outp
};

inline uint64_t compute_policy_cache_key(
    const CompiledPolicy* pol,
    const std::vector<uint32_t>* extra_allow,
    const ToolTokens& tool = {},
    const ThinkConfig& think = {}) noexcept
{
    uint64_t h = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(pol);
    h *= 1099511628211ULL;
    if (extra_allow) {
        for (uint32_t t : *extra_allow) {
            h ^= uint64_t(t) + 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
    }
    if (tool.enabled()) {
        h ^= uint64_t(tool.open_id) + 0x517cc1b727220a95ULL;
        h *= 1099511628211ULL;
        h ^= uint64_t(tool.close_id) + 0x94d049bb133111ebULL;
        h *= 1099511628211ULL;
    }
    if (think.enabled()) {
        h ^= uint64_t(think.tokens.open_id) + 0x2545f4914f6cdd1dULL;
        h *= 1099511628211ULL;
        h ^= uint64_t(think.tokens.close_id) + 0xbf58476d1ce4e5b9ULL;
        h *= 1099511628211ULL;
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

// Parse "open,close" or "open,close,start[,min_vis[,allow_tool[,allow_eos]]]".
inline bool parse_lang_think(
    const std::string& csv, uint32_t vocab_size, ThinkConfig& out, bool& out_start_in_think) noexcept
{
    out = ThinkConfig{};
    out_start_in_think = false;
    std::vector<unsigned long> vals;
    size_t pos = 0;
    while (pos <= csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string part = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (part.empty()) return false;
        char* endp = nullptr;
        unsigned long v = std::strtoul(part.c_str(), &endp, 10);
        if (endp == part.c_str() || *endp != '\0') return false;
        vals.push_back(v);
        if (comma == std::string::npos) break;
        pos = comma + 1;
        if (vals.size() > 6) return false;
    }
    if (vals.size() < 2 || vals.size() > 6) return false;
    if (vals[0] >= vocab_size || vals[1] >= vocab_size || vals[0] == vals[1]) return false;
    out.tokens.open_id = uint32_t(vals[0]);
    out.tokens.close_id = uint32_t(vals[1]);
    if (vals.size() >= 3) out_start_in_think = (vals[2] != 0ul);
    if (vals.size() >= 4) out.min_vis_reserve = uint32_t(std::min<unsigned long>(vals[3], 0x7FFFFFFFul));
    if (vals.size() >= 5) out.allow_tool = (vals[4] != 0ul);
    if (vals.size() >= 6) out.allow_eos = (vals[5] != 0ul);
    return true;
}

// Engine-side single source of truth: scan rendered prompt tokens for an unclosed <think>.
template <typename TokT>
inline bool detect_prompt_think(
    const TokT* prompt_tokens, size_t n_tokens, const ThinkConfig& think) noexcept
{
    if (!think.enabled() || !prompt_tokens || n_tokens == 0) return false;
    for (size_t i = n_tokens; i > 0; --i) {
        const TokT t = prompt_tokens[i - 1];
        if (t < 0) continue;
        const uint64_t ut = static_cast<uint64_t>(t);
        if (ut == think.tokens.close_id) return false;
        if (ut == think.tokens.open_id) return true;
    }
    return false;
}

inline bool is_visible_text_token(const CompiledPolicy& pol, uint32_t tok) noexcept {
    if (tok >= pol.vocab_size) return false;
    const uint8_t tt = pol.tok_types[tok];
    return (tt == 1 || tt == 6) && (pol.tok_offsets[tok + 1] > pol.tok_offsets[tok]);
}

// Thread-safe shared-ownership NORMAL/BYTE non-empty token bitset [bit_words*2] for exact CPU/CUDA MTHR parity.
inline std::shared_ptr<const std::vector<uint32_t>> get_normal_byte_bits_u32(const CompiledPolicy& pol) {
    const uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint32_t>>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    std::vector<uint64_t> tmp64(words64, 0ULL);
    for (uint32_t t = 0; t < pol.vocab_size; ++t) {
        if (is_visible_text_token(pol, t))
            tmp64[t >> 6] |= 1ULL << (t & 63u);
    }
    auto bits = std::make_shared<std::vector<uint32_t>>(words32, 0u);
    std::memcpy(bits->data(), tmp64.data(), words32 * sizeof(uint32_t));
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();
    cache.emplace(key, bits);
    return bits;
}

inline bool is_extra_allowed(const std::vector<uint32_t>* extra_allow, uint32_t tok) noexcept {
    return extra_allow && !extra_allow->empty() &&
           std::binary_search(extra_allow->begin(), extra_allow->end(), tok);
}

inline void sanitize_channel_configs(const CompiledPolicy& pol, ToolTokens& tool, ThinkConfig& think) noexcept {
    if (tool.enabled()) {
        if (tool.open_id >= pol.vocab_size || tool.close_id >= pol.vocab_size ||
            tool.open_id == tool.close_id || pol.is_eos_flag[tool.open_id] || pol.is_eos_flag[tool.close_id]) {
            tool = ToolTokens{};
        }
    }
    if (think.enabled()) {
        if (think.tokens.open_id >= pol.vocab_size || think.tokens.close_id >= pol.vocab_size ||
            think.tokens.open_id == think.tokens.close_id ||
            pol.is_eos_flag[think.tokens.open_id] || pol.is_eos_flag[think.tokens.close_id]) {
            think = ThinkConfig{};
        }
    }
    if (tool.enabled() && think.enabled()) {
        if (think.tokens.open_id == tool.open_id || think.tokens.open_id == tool.close_id ||
            think.tokens.close_id == tool.open_id || think.tokens.close_id == tool.close_id) {
            think = ThinkConfig{};
        }
    }
}

inline uint32_t eff_vis_reserve(const ThinkConfig& think, bool vis_emitted) noexcept {
    return vis_emitted ? 0u : think.min_vis_reserve;
}

inline uint32_t think_close_cost(const ThinkConfig& think, bool vis_emitted) noexcept {
    return (think.allow_eos && eff_vis_reserve(think, vis_emitted) == 0u) ? 0u : 1u;
}

inline uint32_t tool_return_reserve(const ThinkConfig& think, Channel return_chan, bool vis_emitted) noexcept {
    return (return_chan == CHAN_THINK && think.enabled())
        ? (think_close_cost(think, vis_emitted) + eff_vis_reserve(think, vis_emitted))
        : eff_vis_reserve(think, vis_emitted);
}

// Thread-safe shared-ownership UTF-8 completion tables for CHAN_THINK.
inline std::shared_ptr<const ThinkUtf8Tables> get_think_utf8_tables(
    const CompiledPolicy& pol,
    const ToolTokens& tool,
    const ThinkConfig& think,
    const std::vector<uint32_t>* extra_allow = nullptr)
{
    uint64_t key = compute_policy_cache_key(&pol, extra_allow);
    key = (key ^ (uint64_t(tool.open_id) + 0x517cc1b727220a95ULL)) * 1099511628211ULL;
    key = (key ^ (uint64_t(tool.close_id) + 0x9e3779b97f4a7c15ULL)) * 1099511628211ULL;
    key = (key ^ (uint64_t(think.tokens.open_id) + 0x2545f4914f6cdd1dULL)) * 1099511628211ULL;
    key = (key ^ (uint64_t(think.tokens.close_id) + 0x94d049bb133111ebULL)) * 1099511628211ULL;

    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const ThinkUtf8Tables>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }

    auto tbl = std::make_shared<ThinkUtf8Tables>();
    tbl->root_complete_bits.assign(pol.bit_words, 0ULL);
    for (int s = 0; s < 8; ++s) tbl->min_close_tokens[s] = (s == 0) ? 0u : DIST_INF;

    if (think.enabled()) {
        auto is_ctrl = [&](uint32_t t) noexcept -> bool {
            if (pol.is_eos_flag[t]) return true;
            if (t == think.tokens.open_id || t == think.tokens.close_id) return true;
            if (tool.enabled() && (t == tool.open_id || t == tool.close_id)) return true;
            return false;
        };
        std::vector<uint32_t> cont_toks;
        std::vector<std::pair<uint32_t, uint8_t>> root_partials;
        for (uint32_t t = 0; t < pol.vocab_size; ++t) {
            if (is_ctrl(t)) continue;
            const uint8_t tt = pol.tok_types[t];
            if (tt != 1 && tt != 6) continue;
            const uint32_t b0 = pol.tok_offsets[t];
            const uint32_t b1 = pol.tok_offsets[t + 1];
            const size_t blen = size_t(b1 - b0);
            if (blen == 0) continue;
            const uint8_t first_b = pol.tok_bytes[b0];
            if (first_b >= 0x80u && first_b <= 0xBFu) cont_toks.push_back(t);
            const uint8_t ns = utf8_step_bytes(UTF8_ST_ROOT, pol.tok_bytes.data() + b0, blen);
            if (ns == UTF8_ST_ROOT) {
                tbl->root_complete_bits[t >> 6] |= 1ULL << (t & 63u);
            } else if (ns < 8u) {
                root_partials.emplace_back(t, ns);
            }
        }
        if (extra_allow) {
            for (uint32_t tid : *extra_allow) {
                if (tid < pol.vocab_size && !is_ctrl(tid) && pol.tok_types[tid] != 1 && pol.tok_types[tid] != 6) {
                    tbl->root_complete_bits[tid >> 6] |= 1ULL << (tid & 63u);
                }
            }
        }
        for (int iter = 0; iter < 7; ++iter) {
            bool changed = false;
            for (uint32_t t : cont_toks) {
                const uint32_t b0 = pol.tok_offsets[t];
                const uint32_t b1 = pol.tok_offsets[t + 1];
                const uint8_t* ptr = pol.tok_bytes.data() + b0;
                const size_t blen = size_t(b1 - b0);
                for (uint8_t s = 1; s < 8; ++s) {
                    const uint8_t ns = utf8_step_bytes(s, ptr, blen);
                    if (ns < 8u && tbl->min_close_tokens[ns] != DIST_INF) {
                        const uint16_t cand = uint16_t(tbl->min_close_tokens[ns] + 1u);
                        if (cand < tbl->min_close_tokens[s]) {
                            tbl->min_close_tokens[s] = cand;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed) break;
        }
        for (const auto& [t, ns] : root_partials) {
            if (tbl->min_close_tokens[ns] != DIST_INF) {
                tbl->root_partial_edges.push_back(ThinkUtf8Edge{t, ns, tbl->min_close_tokens[ns]});
            }
        }
        for (uint32_t t : cont_toks) {
            const uint32_t b0 = pol.tok_offsets[t];
            const uint32_t b1 = pol.tok_offsets[t + 1];
            const uint8_t* ptr = pol.tok_bytes.data() + b0;
            const size_t blen = size_t(b1 - b0);
            for (uint8_t s = 1; s < 8; ++s) {
                const uint8_t ns = utf8_step_bytes(s, ptr, blen);
                if (ns < 8u && tbl->min_close_tokens[ns] != DIST_INF) {
                    tbl->mid_edges[s].push_back(ThinkUtf8Edge{t, ns, tbl->min_close_tokens[ns]});
                }
            }
        }
    }

    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();  // Safe: callers hold std::shared_ptr<const ThinkUtf8Tables>!
    cache.emplace(key, tbl);
    return tbl;
}

// Single source of truth for CH_TOOL token admissibility.
inline bool is_tool_token_allowed(
    const CompiledPolicy& pol, const ToolTokens& tool, uint32_t tok, uint32_t rem_after,
    const ThinkConfig& think = ThinkConfig{}, Channel return_chan = CHAN_VIS, bool vis_emitted = false) noexcept
{
    if (!tool.enabled() || tok >= pol.vocab_size || pol.is_eos_flag[tok]) return false;
    if (tok == tool.open_id) return false;
    if (think.enabled() && (tok == think.tokens.open_id || tok == think.tokens.close_id)) return false;
    const uint32_t ret_req = tool_return_reserve(think, return_chan, vis_emitted);
    if (tok == tool.close_id) return rem_after >= ret_req;
    if (rem_after < 1u + ret_req) return false;
    return (pol.tok_types[tok] == 1 || pol.tok_types[tok] == 6) &&
           (pol.tok_offsets[tok + 1] > pol.tok_offsets[tok]);
}

// Thread-safe shared-ownership TOOL mask cache (safe across concurrent workers & evictions).
inline std::shared_ptr<const std::vector<uint32_t>> get_tool_full_mask_u32(
    const CompiledPolicy& pol, const ToolTokens& tool, const ThinkConfig& think = ThinkConfig{})
{
    uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    key = (key ^ uint64_t(tool.open_id)) * 1099511628211ULL;
    key = (key ^ uint64_t(tool.close_id)) * 1099511628211ULL;
    key = (key ^ uint64_t(think.enabled() ? think.tokens.open_id : UINT32_MAX)) * 1099511628211ULL;
    key = (key ^ uint64_t(think.enabled() ? think.tokens.close_id : UINT32_MAX)) * 1099511628211ULL;

    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint32_t>>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }

    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    std::vector<uint64_t> tmp64(words64, 0ULL);
    const uint32_t dummy_rem = 1u + tool_return_reserve(think, CHAN_VIS, true);
    for (uint32_t t = 0; t < pol.vocab_size; ++t) {
        if (is_tool_token_allowed(pol, tool, t, dummy_rem, think, CHAN_VIS, true))
            tmp64[t >> 6] |= 1ULL << (t & 63u);
    }
    auto mask = std::make_shared<std::vector<uint32_t>>(words32, 0u);
    std::memcpy(mask->data(), tmp64.data(), words32 * sizeof(uint32_t));

    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();  // Safe: callers hold std::shared_ptr!
    cache.emplace(key, mask);
    return mask;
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

// Thread-safe immutable policy cache (never cleared; returned pointer stays valid for process lifetime).
inline std::shared_ptr<const CompiledPolicy> load_profile_shared(
    const std::string& profile, uint32_t expected_vocab, std::string& err)
{
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const CompiledPolicy>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(profile); it != cache.end()) {
            if (it->second->vocab_size != expected_vocab) {
                err = "STRATA_Q4LP_TABLE vocab mismatch";
                return nullptr;
            }
            return it->second;
        }
    }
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
        auto sp = std::make_shared<CompiledPolicy>(load_policy_file(path.c_str(), expected_vocab));
        std::lock_guard<std::mutex> lk(mu);
        auto [it, _] = cache.emplace(profile, std::move(sp));
        return it->second;
    } catch (const std::exception& ex) {
        err = ex.what();
        return nullptr;
    }
}

inline const CompiledPolicy* load_profile_cached(const std::string& profile, uint32_t expected_vocab, std::string& err) {
    auto sp = load_profile_shared(profile, expected_vocab, err);
    return sp ? sp.get() : nullptr;
}

// Single source of truth for token admissibility & state transition across VIS, TOOL, and THINK.
inline bool step_channel_state(
    const CompiledPolicy& pol,
    const ToolTokens& tool,
    const ThinkConfig& think,
    const ThinkUtf8Tables* think_tbl,
    const std::vector<uint32_t>* extra_allow,
    const ChannelState& cur,
    uint32_t tok,
    uint32_t rem_after,
    ChannelState& nxt) noexcept
{
    if (tok >= pol.vocab_size) return false;
    nxt = cur;

    if (cur.chan == CHAN_TOOL) {
        if (!is_tool_token_allowed(pol, tool, tok, rem_after, think, cur.tool_return_chan, cur.vis_emitted))
            return false;
        if (tok == tool.close_id) {
            nxt.dfa_state = 0;
            nxt.chan = cur.tool_return_chan;
            nxt.tool_return_chan = CHAN_VIS;
            nxt.think_utf8_state = UTF8_ST_ROOT;
        }
        return true;
    }

    if (cur.chan == CHAN_THINK) {
        if (!think.enabled()) return false;
        if (tok == think.tokens.open_id) return false;
        const uint32_t close_req = eff_vis_reserve(think, cur.vis_emitted);
        const uint32_t text_req = think_close_cost(think, cur.vis_emitted) + close_req;
        if (pol.is_eos_flag[tok]) {
            if (!(think.allow_eos && cur.think_utf8_state == UTF8_ST_ROOT && close_req == 0u)) return false;
            return true;
        }
        if (tok == think.tokens.close_id) {
            if (cur.think_utf8_state != UTF8_ST_ROOT || rem_after < close_req) return false;
            nxt.dfa_state = 0;
            nxt.chan = CHAN_VIS;
            nxt.think_utf8_state = UTF8_ST_ROOT;
            return true;
        }
        if (tool.enabled()) {
            if (tok == tool.open_id) {
                if (!(think.allow_tool && cur.think_utf8_state == UTF8_ST_ROOT && rem_after >= 1u + text_req))
                    return false;
                nxt.dfa_state = 0;
                nxt.chan = CHAN_TOOL;
                nxt.tool_return_chan = CHAN_THINK;
                nxt.think_utf8_state = UTF8_ST_ROOT;
                return true;
            }
            if (tok == tool.close_id) return false;
        }
        const uint8_t tt = pol.tok_types[tok];
        if (tt == 1 || tt == 6) {
            const uint32_t b0 = pol.tok_offsets[tok];
            const uint32_t b1 = pol.tok_offsets[tok + 1];
            if (b1 <= b0) return false;
            const uint8_t ns = utf8_step_bytes(cur.think_utf8_state, pol.tok_bytes.data() + b0, size_t(b1 - b0));
            if (ns >= 8u) return false;
            const uint16_t ucost = think_tbl ? think_tbl->min_close_tokens[ns] : (ns == 0u ? 0u : 1u);
            if (ucost == DIST_INF || rem_after < uint32_t(ucost) + text_req) return false;
            nxt.think_utf8_state = ns;
            return true;
        }
        if (cur.think_utf8_state == UTF8_ST_ROOT && rem_after >= text_req && is_extra_allowed(extra_allow, tok)) {
            return true;
        }
        return false;
    }

    // CHAN_VIS
    const uint32_t vis_res = eff_vis_reserve(think, cur.vis_emitted);
    if (pol.is_eos_flag[tok]) {
        if (cur.dfa_state >= pol.dfa.num_roots || vis_res > 0u) return false;
        return true;
    }
    if (tool.enabled()) {
        if (tok == tool.open_id) {
            if (cur.dfa_state >= pol.dfa.num_roots || rem_after < 1u + vis_res) return false;
            nxt.dfa_state = 0;
            nxt.chan = CHAN_TOOL;
            nxt.tool_return_chan = CHAN_VIS;
            return true;
        }
        if (tok == tool.close_id) return false;
    }
    if (think.enabled()) {
        if (tok == think.tokens.open_id) {
            const uint32_t need = std::max(1u, think_close_cost(think, cur.vis_emitted) + vis_res);
            if (cur.dfa_state >= pol.dfa.num_roots || rem_after < need) return false;
            nxt.dfa_state = 0;
            nxt.chan = CHAN_THINK;
            nxt.think_utf8_state = UTF8_ST_ROOT;
            return true;
        }
        if (tok == think.tokens.close_id) return false;
    }
    if (cur.dfa_state < pol.dfa.num_roots && is_extra_allowed(extra_allow, tok)) {
        const bool is_vis = is_visible_text_token(pol, tok);
        if (!is_vis && rem_after < vis_res) return false;
        nxt.dfa_state = 0;
        nxt.chan = CHAN_VIS;
        if (is_vis) nxt.vis_emitted = true;
        return true;
    }
    if (!pol.is_allowed(cur.dfa_state, tok, rem_after)) return false;
    uint16_t dfa_nxt = pol.advance_token(cur.dfa_state, tok);
    if (dfa_nxt == INVALID_STATE || pol.closing_distance[dfa_nxt] > rem_after) return false;
    nxt.dfa_state = dfa_nxt;
    nxt.chan = CHAN_VIS;
    if (is_visible_text_token(pol, tok)) nxt.vis_emitted = true;
    return true;
}

// Backward-compatible VIS/TOOL overload.
inline bool step_channel_state(
    const CompiledPolicy& pol, const ToolTokens& tool, const std::vector<uint32_t>* extra_allow,
    uint16_t cur_st, Channel cur_ch, uint32_t tok, uint32_t rem_after,
    uint16_t& next_st, Channel& next_ch) noexcept
{
    ChannelState cur{cur_st, cur_ch, CHAN_VIS, UTF8_ST_ROOT, false};
    ChannelState nxt{};
    if (!step_channel_state(pol, tool, ThinkConfig{}, nullptr, extra_allow, cur, tok, rem_after, nxt))
        return false;
    next_st = nxt.dfa_state;
    next_ch = nxt.chan;
    return true;
}

inline ActiveWindow preview_window(
    const CompiledPolicy& pol, const ChannelState& committed,
    const int32_t* draft_tokens, int T, bool merged, int64_t produced_n, int64_t max_new,
    float mthr_delta = 0.0f, const std::vector<uint32_t>* extra_allow = nullptr,
    float mthr_margin = 0.5f, RequestTelemetry* telemetry = nullptr,
    ToolTokens tool = {}, ThinkConfig think = {}, uint16_t* bad_rows_mask = nullptr)
{
    sanitize_channel_configs(pol, tool, think);
    std::shared_ptr<const ThinkUtf8Tables> think_tbl =
        think.enabled() ? get_think_utf8_tables(pol, tool, think, extra_allow) : nullptr;
    ActiveWindow w{&pol, {}, {}, {}, {}, {}, {}, mthr_delta, mthr_margin, extra_allow,
                   compute_policy_cache_key(&pol, extra_allow, tool, think), telemetry, tool, think, think_tbl, bad_rows_mask};
    w.states.reserve(size_t(T));
    w.chans.reserve(size_t(T));
    w.tool_return_chans.reserve(size_t(T));
    w.think_utf8_states.reserve(size_t(T));
    w.vis_emitted_flags.reserve(size_t(T));
    w.remaining.reserve(size_t(T));

    ChannelState hyp = committed;
    if (hyp.chan == CHAN_TOOL && !tool.enabled()) hyp.chan = CHAN_VIS;
    if (hyp.chan == CHAN_THINK && !think.enabled()) hyp.chan = CHAN_VIS;
    bool hyp_valid = true;

    for (int row = 0; row < T; ++row) {
        if (row != 0 && !merged) {
            int32_t tok = draft_tokens[row];
            int64_t rem_prev_i = max_new - produced_n - (row - 1) - 1;
            uint32_t rem_prev = rem_prev_i > 0 ? uint32_t(rem_prev_i) : 0u;
            if (!hyp_valid || tok < 0 || uint32_t(tok) >= pol.vocab_size || pol.is_eos_flag[uint32_t(tok)]) {
                hyp_valid = false;
            } else {
                ChannelState nxt{};
                if (step_channel_state(pol, tool, think, think_tbl.get(), extra_allow, hyp, uint32_t(tok), rem_prev, nxt)) {
                    hyp = nxt;
                } else {
                    hyp_valid = false;
                }
            }
        }
        ChannelState eff = hyp_valid ? hyp : ChannelState{};
        int64_t rem = max_new - produced_n - (merged ? 0 : row) - 1;
        w.states.push_back(eff.dfa_state);
        w.chans.push_back(eff.chan);
        w.tool_return_chans.push_back(eff.tool_return_chan);
        w.think_utf8_states.push_back(eff.think_utf8_state);
        w.vis_emitted_flags.push_back(eff.vis_emitted ? 1u : 0u);
        w.remaining.push_back(rem > 0 ? uint32_t(rem) : 0u);
    }
    return w;
}

// Backward-compatible overload (VIS + TOOL without THINK).
inline ActiveWindow preview_window(
    const CompiledPolicy& pol, uint16_t committed_state, Channel committed_chan,
    const int32_t* draft_tokens, int T, bool merged, int64_t produced_n, int64_t max_new,
    float mthr_delta = 0.0f, const std::vector<uint32_t>* extra_allow = nullptr,
    float mthr_margin = 0.5f, RequestTelemetry* telemetry = nullptr, ToolTokens tool = {})
{
    ChannelState cs{committed_state, committed_chan, CHAN_VIS, UTF8_ST_ROOT, false};
    return preview_window(pol, cs, draft_tokens, T, merged, produced_n, max_new,
                          mthr_delta, extra_allow, mthr_margin, telemetry, tool, ThinkConfig{});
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

// Thread-safe shared-ownership L2-resident root bitsets [num_roots * (bit_words*2)] for rem >= 4.
inline std::shared_ptr<const std::vector<uint32_t>> get_root_full_masks_u32(
    const CompiledPolicy& pol,
    const std::vector<uint32_t>* extra_allow = nullptr,
    ToolTokens tool = {},
    ThinkConfig think = {})
{
    sanitize_channel_configs(pol, tool, think);
    const uint64_t key = compute_policy_cache_key(&pol, extra_allow, tool, think);
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint32_t>>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    const uint32_t nroots = std::min<uint32_t>(pol.dfa.num_roots, 4u);
    auto masks = std::make_shared<std::vector<uint32_t>>(nroots * words32, 0u);
    std::vector<uint64_t> tmp64(words64);
    for (uint32_t r = 0; r < nroots; ++r) {
        pol.fill_valid_bitset(uint16_t(r), 16u, tmp64.data());
        if (extra_allow) {
            for (uint32_t tok : *extra_allow)
                if (tok < pol.vocab_size) tmp64[tok >> 6] |= 1ULL << (tok & 63u);
        }
        if (tool.enabled()) {
            tmp64[tool.open_id >> 6] |= 1ULL << (tool.open_id & 63u);
            tmp64[tool.close_id >> 6] &= ~(1ULL << (tool.close_id & 63u));
        }
        if (think.enabled()) {
            tmp64[think.tokens.open_id >> 6] |= 1ULL << (think.tokens.open_id & 63u);
            tmp64[think.tokens.close_id >> 6] &= ~(1ULL << (think.tokens.close_id & 63u));
        }
        std::memcpy(masks->data() + size_t(r) * words32, tmp64.data(), words32 * sizeof(uint32_t));
    }
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();  // Safe: callers hold std::shared_ptr!
    cache.emplace(key, masks);
    return masks;
}

inline ChannelState row_channel_state(const ActiveWindow& w, size_t row) noexcept {
    ChannelState cs{};
    cs.dfa_state = w.states[row];
    cs.chan = (row < w.chans.size()) ? w.chans[row] : CHAN_VIS;
    cs.tool_return_chan = (row < w.tool_return_chans.size()) ? w.tool_return_chans[row] : CHAN_VIS;
    cs.think_utf8_state = (row < w.think_utf8_states.size()) ? w.think_utf8_states[row] : UTF8_ST_ROOT;
    cs.vis_emitted = (row < w.vis_emitted_flags.size()) ? (w.vis_emitted_flags[row] != 0u) : false;
    return cs;
}

// Fill exact 64-bit mask for one ActiveWindow row (bit-exact with step_channel_state).
inline void fill_row_mask64(const ActiveWindow& w, size_t row, std::vector<uint64_t>& out64) {
    const CompiledPolicy& pol = *w.policy;
    const size_t words64 = pol.bit_words;
    out64.assign(words64, 0ULL);
    const ChannelState cs = row_channel_state(w, row);
    const uint32_t rem = w.remaining[row];

    if (cs.chan == CHAN_TOOL) {
        if (!w.tool.enabled()) return;
        const uint32_t ret_req = tool_return_reserve(w.think, cs.tool_return_chan, cs.vis_emitted);
        if (rem < ret_req) return;
        if (rem == ret_req) {
            out64[w.tool.close_id >> 6] |= 1ULL << (w.tool.close_id & 63u);
            return;
        }
        auto tmask = get_tool_full_mask_u32(pol, w.tool, w.think);
        std::memcpy(out64.data(), tmask->data(), words64 * sizeof(uint64_t));
        return;
    }

    if (cs.chan == CHAN_THINK) {
        if (!w.think.enabled() || !w.think_tables) return;
        const auto& tbl = *w.think_tables;
        const uint32_t close_req = eff_vis_reserve(w.think, cs.vis_emitted);
        const uint32_t text_req = think_close_cost(w.think, cs.vis_emitted) + close_req;
        if (cs.think_utf8_state == UTF8_ST_ROOT) {
            if (rem >= text_req) {
                std::memcpy(out64.data(), tbl.root_complete_bits.data(), words64 * sizeof(uint64_t));
                for (const auto& pe : tbl.root_partial_edges) {
                    if (rem >= uint32_t(pe.close_cost) + text_req)
                        out64[pe.tok >> 6] |= 1ULL << (pe.tok & 63u);
                }
            }
            if (rem >= close_req)
                out64[w.think.tokens.close_id >> 6] |= 1ULL << (w.think.tokens.close_id & 63u);
            if (w.think.allow_eos && close_req == 0u) {
                for (uint32_t eid : pol.eos_ids) out64[eid >> 6] |= 1ULL << (eid & 63u);
            }
            if (w.think.allow_tool && w.tool.enabled() && rem >= 1u + text_req) {
                out64[w.tool.open_id >> 6] |= 1ULL << (w.tool.open_id & 63u);
            }
        } else if (cs.think_utf8_state < 8u) {
            for (const auto& me : tbl.mid_edges[cs.think_utf8_state]) {
                if (rem >= uint32_t(me.close_cost) + text_req)
                    out64[me.tok >> 6] |= 1ULL << (me.tok & 63u);
            }
        }
        return;
    }

    // CHAN_VIS
    pol.fill_valid_bitset(cs.dfa_state, rem, out64.data());
    const bool at_root = cs.dfa_state < pol.dfa.num_roots;
    const uint32_t vis_res = eff_vis_reserve(w.think, cs.vis_emitted);
    if (at_root && w.extra_allow) {
        for (uint32_t tok : *w.extra_allow) {
            if (tok < pol.vocab_size && (is_visible_text_token(pol, tok) || rem >= vis_res))
                out64[tok >> 6] |= 1ULL << (tok & 63u);
        }
    }
    if (vis_res > 0u) {
        for (uint32_t eid : pol.eos_ids) out64[eid >> 6] &= ~(1ULL << (eid & 63u));
    }
    if (w.tool.enabled()) {
        if (at_root && rem >= 1u + vis_res)
            out64[w.tool.open_id >> 6] |= 1ULL << (w.tool.open_id & 63u);
        else
            out64[w.tool.open_id >> 6] &= ~(1ULL << (w.tool.open_id & 63u));
        out64[w.tool.close_id >> 6] &= ~(1ULL << (w.tool.close_id & 63u));
    }
    if (w.think.enabled()) {
        const uint32_t need = std::max(1u, think_close_cost(w.think, cs.vis_emitted) + vis_res);
        if (at_root && rem >= need)
            out64[w.think.tokens.open_id >> 6] |= 1ULL << (w.think.tokens.open_id & 63u);
        else
            out64[w.think.tokens.open_id >> 6] &= ~(1ULL << (w.think.tokens.open_id & 63u));
        out64[w.think.tokens.close_id >> 6] &= ~(1ULL << (w.think.tokens.close_id & 63u));
    }
}

// Zero-PCIe VIS slot selector + shared scratch TOOL/THINK masks + per-row no_mthr_mask!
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
    int shared_think_slot = -1;
    const size_t n = std::min<size_t>(w.states.size(), 16);

    for (size_t row = 0; row < n; ++row) {
        const ChannelState cs = row_channel_state(w, row);
        const uint32_t rem = w.remaining[row];

        if (cs.chan == CHAN_TOOL && w.tool.enabled()) {
            no_mthr_mask |= uint16_t(1u << row);
            const uint32_t ret_req = tool_return_reserve(w.think, cs.tool_return_chan, cs.vis_emitted);
            if (rem >= 1u + ret_req) {
                if (shared_tool_slot < 0) {
                    auto tmask = get_tool_full_mask_u32(pol, w.tool, w.think);
                    const size_t off = custom_u32.size();
                    custom_u32.resize(off + words32);
                    std::memcpy(custom_u32.data() + off, tmask->data(), words32 * sizeof(uint32_t));
                    shared_tool_slot = 4 + n_custom++;
                }
                row_slots[row] = shared_tool_slot;
            } else {
                fill_row_mask64(w, row, tmp64);
                const size_t off = custom_u32.size();
                custom_u32.resize(off + words32);
                std::memcpy(custom_u32.data() + off, tmp64.data(), words32 * sizeof(uint32_t));
                row_slots[row] = 4 + n_custom++;
            }
        } else if (cs.chan == CHAN_THINK && w.think.enabled()) {
            no_mthr_mask |= uint16_t(1u << row);
            const uint32_t close_req = eff_vis_reserve(w.think, cs.vis_emitted);
            const uint32_t text_req = think_close_cost(w.think, cs.vis_emitted) + close_req;
            // Share one scratch slot across steady-state root THINK rows (rem >= 4 + text_req).
            const bool steady_think =
                (cs.think_utf8_state == UTF8_ST_ROOT) && (rem >= 4u + text_req) &&
                (!w.think.allow_eos || close_req == 0u);
            if (steady_think && shared_think_slot >= 0) {
                row_slots[row] = shared_think_slot;
            } else {
                fill_row_mask64(w, row, tmp64);
                const size_t off = custom_u32.size();
                custom_u32.resize(off + words32);
                std::memcpy(custom_u32.data() + off, tmp64.data(), words32 * sizeof(uint32_t));
                const int slot_id = 4 + n_custom++;
                if (steady_think) shared_think_slot = slot_id;
                row_slots[row] = slot_id;
            }
        } else if (cs.dfa_state < nroots && rem >= 4u && eff_vis_reserve(w.think, cs.vis_emitted) == 0u) {
            row_slots[row] = int(cs.dfa_state);
        } else {
            fill_row_mask64(w, row, tmp64);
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

// Theorem 4 (Greedy Optimistic Fast-Path): mathematically identical to GPU mask + MTHR across VIS, TOOL, and THINK rows.
inline bool greedy_fast_path_all_valid(const ActiveWindow& w, const volatile int32_t* h_out, int T) noexcept {
    if (!w.policy || !h_out || T <= 0 || T > 16 || size_t(T) != w.states.size()) return false;
    const CompiledPolicy& pol = *w.policy;
    for (int row = 0; row < T; ++row) {
        const int32_t tok = h_out[row];
        if (tok < 0 || uint32_t(tok) >= pol.vocab_size) return false;
        const ChannelState cs = row_channel_state(w, size_t(row));
        ChannelState dummy_nxt{};
        if (!step_channel_state(pol, w.tool, w.think, w.think_tables.get(), w.extra_allow,
                                cs, uint32_t(tok), w.remaining[size_t(row)], dummy_nxt)) {
            return false;
        }
    }
    return true;
}

inline Status mask_and_sample_greedy_window(
    const ActiveWindow& w, const float* logits, int T, int32_t* out_tokens) noexcept
{
    if (!w.policy || !logits || !out_tokens || T <= 0 || T > 16 || size_t(T) != w.states.size())
        return STATUS_INVALID_STATE;
    const CompiledPolicy& pol = *w.policy;
    const uint32_t V = pol.vocab_size;
    std::vector<uint64_t> mask64;
    for (int row = 0; row < T; ++row) {
        const ChannelState cs = row_channel_state(w, size_t(row));
        const bool is_passthrough = (cs.chan == CHAN_TOOL || cs.chan == CHAN_THINK);
        const float* row_logits = logits + size_t(row) * V;
        fill_row_mask64(w, size_t(row), mask64);

        const float ninf = -std::numeric_limits<float>::infinity();
        float max_valid = ninf, max_forbid = ninf;
        uint32_t best_tok = V;
        for (uint32_t t = 0; t < V; ++t) {
            const bool ok = ((mask64[t >> 6] >> (t & 63u)) & 1ULL) != 0ULL;
            const float v = row_logits[t];
            if (ok) {
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                    out_tokens[row] = -2;
                    return STATUS_NON_FINITE;
                }
                if (!std::isinf(v) && (best_tok == V || v > max_valid || (v == max_valid && t < best_tok))) {
                    max_valid = v;
                    best_tok = t;
                }
            } else if (!is_passthrough && std::isfinite(v)) {
                const uint8_t tt = pol.tok_types[t];
                if ((tt == 1 || tt == 6) && pol.tok_offsets[t + 1] > pol.tok_offsets[t] && v > max_forbid) {
                    max_forbid = v;
                }
            }
        }
        if (best_tok >= V) {
            out_tokens[row] = -1;
            return STATUS_EMPTY_SUPPORT;
        }
        // Apply MTHR boost on CHAN_VIS root rows when triggered (strict parity with GPU kernel).
        if (!is_passthrough && w.mthr_delta > 0.0f && cs.dfa_state < pol.dfa.num_roots &&
            max_forbid > max_valid + w.mthr_margin) {
            const uint64_t* root_bits = pol.root_complete_bits.data() + size_t(cs.dfa_state) * pol.bit_words;
            const float fmax = std::numeric_limits<float>::max();
            float bv = ninf;
            uint32_t bt = V;
            for (uint32_t t = 0; t < V; ++t) {
                if (((mask64[t >> 6] >> (t & 63u)) & 1ULL) == 0ULL) continue;
                float v = row_logits[t];
                if (!std::isfinite(v)) continue;
                const uint64_t bit = 1ULL << (t & 63u);
                if ((root_bits[t >> 6] & pol.target_script_bits[t >> 6]) & bit) {
                    v = (v > fmax - w.mthr_delta) ? fmax : (v + w.mthr_delta);
                }
                if (bt == V || v > bv || (v == bv && t < bt)) {
                    bv = v;
                    bt = t;
                }
            }
            best_tok = bt;
        }
        out_tokens[row] = int32_t(best_tok);
    }
    return STATUS_OK;
}

// Atomic pre-KV commit barrier supporting VIS, TOOL, and THINK (never mutates io on rejection).
inline Status commit_barrier(
    const CompiledPolicy& pol, ChannelState& io, const int32_t* outp, int count,
    int64_t produced_n, int64_t max_new, int64_t& io_partial_pieces,
    const std::vector<uint32_t>* extra_allow = nullptr,
    ToolTokens tool = {}, ThinkConfig think = {}, uint16_t bad_rows_mask = 0u) noexcept
{
    try {
    if (count <= 0 || max_new <= produced_n) return STATUS_BUDGET_EXCEEDED;
    if (bad_rows_mask != 0u) {
        for (int i = 0; i < count && i < 16; ++i) {
            if ((bad_rows_mask >> i) & 1u) return STATUS_REJECTED_COMMIT;
        }
    }
    sanitize_channel_configs(pol, tool, think);
    uint32_t rem_before = uint32_t(std::min<int64_t>(max_new - produced_n, 0x7FFFFFFFLL));
    if (!tool.enabled() && !think.enabled() && (!extra_allow || extra_allow->empty())) {
        if (io.chan != CHAN_VIS) return STATUS_REJECTED_COMMIT;
        uint16_t st = io.dfa_state;
        Status rc = pol.commit_tokens(st, outp, count, rem_before, io_partial_pieces);
        if (rc == STATUS_OK) {
            io.dfa_state = st;
            io.vis_emitted = true;
        }
        return rc;
    }
    if (!outp || uint32_t(count) > rem_before || io.dfa_state >= pol.dfa.num_states)
        return STATUS_REJECTED_COMMIT;

    std::shared_ptr<const ThinkUtf8Tables> think_tbl =
        think.enabled() ? get_think_utf8_tables(pol, tool, think, extra_allow) : nullptr;

    ChannelState cur = io;
    if (cur.chan == CHAN_TOOL && !tool.enabled()) return STATUS_REJECTED_COMMIT;
    if (cur.chan == CHAN_THINK && !think.enabled()) return STATUS_REJECTED_COMMIT;
    int64_t parts = io_partial_pieces;

    for (int i = 0; i < count; ++i) {
        if (outp[i] < 0) return STATUS_REJECTED_COMMIT;
        uint32_t tok = uint32_t(outp[i]);
        if (tok >= pol.vocab_size) return STATUS_REJECTED_COMMIT;
        uint32_t rem_after = rem_before - uint32_t(i) - 1u;
        if (pol.is_eos_flag[tok]) {
            if (i + 1 != count) return STATUS_REJECTED_COMMIT;
            ChannelState nxt{};
            if (!step_channel_state(pol, tool, think, think_tbl.get(), extra_allow, cur, tok, rem_after, nxt))
                return STATUS_REJECTED_COMMIT;
            io = nxt;
            io_partial_pieces = parts;
            return STATUS_OK;
        }
        ChannelState nxt{};
        if (!step_channel_state(pol, tool, think, think_tbl.get(), extra_allow, cur, tok, rem_after, nxt))
            return STATUS_REJECTED_COMMIT;
        if (nxt.chan == CHAN_VIS && nxt.dfa_state >= pol.dfa.num_roots) ++parts;
        cur = nxt;
    }
    io = cur;
    io_partial_pieces = parts;
    return STATUS_OK;
    } catch (...) {
        return STATUS_INVALID_STATE;
    }
}

// Backward-compatible overload (VIS + TOOL without THINK).
inline Status commit_barrier(
    const CompiledPolicy& pol, uint16_t& io_state, Channel& io_chan, const int32_t* outp, int count,
    int64_t produced_n, int64_t max_new, int64_t& io_partial_pieces,
    const std::vector<uint32_t>* extra_allow = nullptr, ToolTokens tool = {}) noexcept
{
    ChannelState cs{io_state, io_chan, CHAN_VIS, UTF8_ST_ROOT, false};
    Status rc = commit_barrier(pol, cs, outp, count, produced_n, max_new, io_partial_pieces, extra_allow, tool, ThinkConfig{});
    if (rc == STATUS_OK) {
        io_state = cs.dfa_state;
        io_chan = cs.chan;
    }
    return rc;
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
