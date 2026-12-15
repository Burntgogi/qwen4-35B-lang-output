#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qwen4::policy {

constexpr uint16_t INVALID_STATE = 0xFFFFu, DIST_INF = 0xFFFFu;
constexpr size_t MAX_Q4LP_BLOB_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t MAX_Q4LP_VOCAB = 2000000u;
constexpr uint32_t MAX_Q4LP_EDGES = 16000000u;
constexpr uint32_t MAX_Q4LP_TOK_BYTES = 128u * 1024u * 1024u;
constexpr uint8_t CP_FORBIDDEN = 0, CP_NEUTRAL = 1, CP_BASE_GENERAL = 2, CP_BASE_KANA = 3,
                  CP_BASE_CYRL = 4, CP_COMB_GENERAL = 5, CP_COMB_KANA = 6, CP_COMB_CYRL = 7;

enum Status : int32_t {
    STATUS_OK = 0, STATUS_EMPTY_SUPPORT = 1, STATUS_NON_FINITE = 2,
    STATUS_INVALID_STATE = 3, STATUS_BUDGET_EXCEEDED = 4, STATUS_REJECTED_COMMIT = 5,
    STATUS_INVALID_FORMAT = 6,
};

struct Edge { uint32_t token; uint16_t next; uint16_t dist; };

struct ByteDfa {
    uint16_t num_roots = 2, num_states = 2;
    std::vector<std::array<uint16_t, 256>> root_trans;
    std::vector<std::array<uint16_t, 64>> mid_trans;

    static inline uint16_t target_root(uint16_t r, uint8_t cls, uint16_t nr) noexcept {
        switch (cls) {
            case CP_NEUTRAL: return 0;
            case CP_BASE_GENERAL: return 1;
            case CP_BASE_KANA: return nr >= 3 ? 2 : INVALID_STATE;
            case CP_BASE_CYRL: return nr >= 4 ? 3 : (nr == 3 ? 2 : INVALID_STATE);
            case CP_COMB_GENERAL: return r == 0 ? INVALID_STATE : r;
            case CP_COMB_KANA: return (nr >= 3 && r == 2) ? 2 : INVALID_STATE;
            case CP_COMB_CYRL: {
                uint16_t cyrl_r = nr >= 4 ? 3 : (nr == 3 ? 2 : INVALID_STATE);
                return (cyrl_r != INVALID_STATE && r == cyrl_r) ? cyrl_r : INVALID_STATE;
            }
            default: return INVALID_STATE;
        }
    }

    static ByteDfa build(const uint8_t* cp_class, uint16_t nr) {
        if (!cp_class || nr < 2 || nr > 4) throw std::invalid_argument("ByteDfa::build");
        ByteDfa d;
        d.num_roots = nr;
        d.root_trans.assign(nr, {});
        for (auto& row : d.root_trans) row.fill(INVALID_STATE);

        struct Hash64 {
            size_t operator()(const std::array<uint16_t, 64>& a) const noexcept {
                uint64_t h = 14695981039346656037ULL;
                for (size_t i = 0; i < 16; ++i) {
                    uint64_t w = 0;
                    std::memcpy(&w, a.data() + i * 4, sizeof(w));
                    h = (h ^ w) * 1099511628211ULL;
                }
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<std::array<uint16_t, 64>, uint16_t, Hash64> intern;
        auto put = [&](const std::array<uint16_t, 64>& row) -> uint16_t {
            if (std::all_of(row.begin(), row.end(), [](uint16_t v) { return v == INVALID_STATE; }))
                return INVALID_STATE;
            if (auto it = intern.find(row); it != intern.end()) return it->second;
            size_t id = size_t(nr) + d.mid_trans.size();
            if (id >= INVALID_STATE) throw std::runtime_error("state limit exceeded");
            d.mid_trans.push_back(row);
            return intern.emplace(row, static_cast<uint16_t>(id)).first->second;
        };
        auto leaf = [&](uint16_t r, uint32_t base) {
            std::array<uint16_t, 64> row;
            for (uint32_t c = 0; c < 64u; ++c) {
                uint8_t k = cp_class[base | c];
                row[c] = k ? target_root(r, k, nr) : INVALID_STATE;
            }
            return put(row);
        };

        for (uint32_t cp = 0; cp < 0x80u; ++cp)
            if (cp_class[cp])
                for (uint16_t r = 0; r < nr; ++r) d.root_trans[r][cp] = target_root(r, cp_class[cp], nr);

        for (uint16_t r = 0; r < nr; ++r) {
            for (uint32_t b0 = 0xC2u; b0 <= 0xDFu; ++b0)
                d.root_trans[r][b0] = leaf(r, (b0 & 0x1Fu) << 6);
            for (uint32_t b0 = 0xE0u; b0 <= 0xEFu; ++b0) {
                std::array<uint16_t, 64> r1; r1.fill(INVALID_STATE);
                uint32_t lo = (b0 == 0xE0u) ? 0x20u : 0u, hi = (b0 == 0xEDu) ? 0x1Fu : 0x3Fu;
                for (uint32_t c1 = lo; c1 <= hi; ++c1) r1[c1] = leaf(r, ((b0 & 0x0Fu) << 12) | (c1 << 6));
                d.root_trans[r][b0] = put(r1);
            }
            for (uint32_t b0 = 0xF0u; b0 <= 0xF4u; ++b0) {
                std::array<uint16_t, 64> r1; r1.fill(INVALID_STATE);
                uint32_t lo = (b0 == 0xF0u) ? 0x10u : 0u, hi = (b0 == 0xF4u) ? 0x0Fu : 0x3Fu;
                for (uint32_t c1 = lo; c1 <= hi; ++c1) {
                    std::array<uint16_t, 64> r2; r2.fill(INVALID_STATE);
                    for (uint32_t c2 = 0; c2 < 64u; ++c2)
                        r2[c2] = leaf(r, ((b0 & 0x07u) << 18) | (c1 << 12) | (c2 << 6));
                    r1[c1] = put(r2);
                }
                d.root_trans[r][b0] = put(r1);
            }
        }
        d.num_states = static_cast<uint16_t>(size_t(nr) + d.mid_trans.size());
        return d;
    }

    inline uint16_t step_byte(uint16_t st, uint8_t b) const noexcept {
        if (st < num_roots) return root_trans[st][b];
        if (st >= num_states || b < 0x80u || b >= 0xC0u) return INVALID_STATE;
        return mid_trans[st - num_roots][b - 0x80u];
    }

    inline uint16_t step_bytes(uint16_t st, const uint8_t* p, size_t n) const noexcept {
        for (size_t i = 0; i < n && st != INVALID_STATE; ++i) st = step_byte(st, p[i]);
        return st;
    }
};

struct CompiledPolicy {
    ByteDfa dfa;
    uint32_t vocab_size = 0, bit_words = 0, cont_token_count = 0;
    uint16_t max_closing_dist = 0;
    std::vector<uint32_t> eos_ids, tok_offsets, root_partial_offs, mid_offs;
    std::vector<uint8_t> is_eos_flag, tok_bytes, tok_types;
    std::vector<uint16_t> closing_distance;
    std::vector<uint64_t> root_complete_bits;
    // Target-script bitset (e.g. Hangul tokens for `ko`, Cyrillic for `ru`) for Mask-Triggered Recovery (MTHR).
    std::vector<uint64_t> target_script_bits;
    std::vector<Edge> root_partial_edges, mid_edges;

    static inline bool is_hangul_or_non_ascii_target(const uint8_t* p, size_t n) noexcept {
        // Checks whether token begins with a non-ASCII multi-byte character (e.g. Hangul/Cyrillic/Kana),
        // skipping optional single leading ASCII space (BPE space-prefixed native words like " 누적").
        size_t i = (n > 1 && p[0] == ' ') ? 1 : 0;
        if (i >= n) return false;
        return p[i] >= 0xC2u;
    }

    static CompiledPolicy compile(
        const ByteDfa& dfa_in, uint32_t V, const uint32_t* offs,
        const uint8_t* bytes, const uint8_t* types, const uint32_t* eos, uint32_t eos_n)
    {
        if (!V || V > 0x3FFFFFFFu || !offs || !types || !eos || !eos_n)
            throw std::invalid_argument("compile: invalid args");
        for (uint32_t t = 0; t < V; ++t)
            if (offs[t] > offs[t + 1]) throw std::invalid_argument("compile: non-monotonic offsets");
        if (offs[V] > 0 && !bytes) throw std::invalid_argument("compile: null token bytes");

        CompiledPolicy p;
        p.dfa = dfa_in; p.vocab_size = V; p.bit_words = uint32_t((uint64_t(V) + 63ULL) >> 6);
        p.tok_offsets.assign(offs, offs + V + 1);
        if (offs[V] > 0) p.tok_bytes.assign(bytes, bytes + offs[V]);
        p.tok_types.assign(types, types + V);
        p.is_eos_flag.assign(V, 0);
        p.eos_ids.assign(eos, eos + eos_n);
        std::sort(p.eos_ids.begin(), p.eos_ids.end());
        p.eos_ids.erase(std::unique(p.eos_ids.begin(), p.eos_ids.end()), p.eos_ids.end());
        for (uint32_t eid : p.eos_ids) {
            if (eid >= V || (types[eid] != 3 && types[eid] != 4)) throw std::invalid_argument("bad EOS");
            p.is_eos_flag[eid] = 1;
        }

        const uint16_t nr = p.dfa.num_roots, ns = p.dfa.num_states;
        std::vector<uint32_t> root_toks, cont_toks;
        root_toks.reserve(V); cont_toks.reserve(256);
        for (uint32_t t = 0; t < V; ++t) {
            if ((types[t] != 1 && types[t] != 6) || offs[t + 1] <= offs[t]) continue;
            uint8_t b0 = bytes[offs[t]];
            ((b0 >= 0x80u && b0 < 0xC0u) ? cont_toks : root_toks).push_back(t);
        }
        p.cont_token_count = static_cast<uint32_t>(cont_toks.size());

        const uint32_t n_mid = ns - nr;
        std::vector<std::vector<Edge>> raw_mid(n_mid);
        std::vector<std::vector<uint16_t>> rev(ns);
        for (uint32_t m = 0; m < n_mid; ++m) {
            uint16_t st = static_cast<uint16_t>(nr + m);
            for (uint32_t t : cont_toks) {
                uint16_t nxt = p.dfa.step_bytes(st, bytes + offs[t], offs[t + 1] - offs[t]);
                if (nxt != INVALID_STATE) { raw_mid[m].push_back({t, nxt, 0}); rev[nxt].push_back(st); }
            }
        }

        p.closing_distance.assign(ns, DIST_INF);
        std::queue<uint16_t> q;
        for (uint16_t r = 0; r < nr; ++r) { p.closing_distance[r] = 0; q.push(r); }
        while (!q.empty()) {
            uint16_t cur = q.front(); q.pop();
            uint16_t nd = static_cast<uint16_t>(p.closing_distance[cur] + 1);
            for (uint16_t prev : rev[cur])
                if (p.closing_distance[prev] == DIST_INF) {
                    p.closing_distance[prev] = nd;
                    p.max_closing_dist = std::max(p.max_closing_dist, nd);
                    q.push(prev);
                }
        }

        p.mid_offs.assign(n_mid + 1, 0);
        for (uint32_t m = 0; m < n_mid; ++m) {
            p.mid_offs[m] = static_cast<uint32_t>(p.mid_edges.size());
            if (p.closing_distance[nr + m] == DIST_INF) continue;
            for (const Edge& e : raw_mid[m])
                if (uint16_t d = p.closing_distance[e.next]; d != DIST_INF)
                    p.mid_edges.push_back({e.token, e.next, d});
        }
        p.mid_offs[n_mid] = static_cast<uint32_t>(p.mid_edges.size());

        p.root_complete_bits.assign(size_t(nr) * p.bit_words, 0ULL);
        p.target_script_bits.assign(p.bit_words, 0ULL);
        p.root_partial_offs.assign(nr + 1, 0);
        std::vector<uint16_t> r0_next(root_toks.size(), INVALID_STATE);
        uint64_t* bits0 = p.root_complete_bits.data();
        for (size_t i = 0; i < root_toks.size(); ++i) {
            uint32_t t = root_toks[i];
            const uint8_t* ptr = bytes + offs[t];
            size_t len = offs[t + 1] - offs[t];
            uint16_t nxt = p.dfa.step_bytes(0, ptr, len);
            r0_next[i] = nxt;
            if (nxt < nr) {
                bits0[t >> 6] |= 1ULL << (t & 63u);
                if (is_hangul_or_non_ascii_target(ptr, len))
                    p.target_script_bits[t >> 6] |= 1ULL << (t & 63u);
            } else if (nxt != INVALID_STATE && p.closing_distance[nxt] != DIST_INF) {
                p.root_partial_edges.push_back({t, nxt, p.closing_distance[nxt]});
            }
        }
        p.root_partial_offs[1] = static_cast<uint32_t>(p.root_partial_edges.size());

        for (uint16_t r = 1; r < nr; ++r) {
            uint64_t* bitsr = p.root_complete_bits.data() + size_t(r) * p.bit_words;
            std::memcpy(bitsr, bits0, size_t(p.bit_words) * sizeof(uint64_t));
            std::array<uint8_t, 256> diff{};
            for (uint32_t b = 0; b < 256u; ++b) diff[b] = p.dfa.root_trans[r][b] != p.dfa.root_trans[0][b];
            for (size_t i = 0; i < root_toks.size(); ++i) {
                uint32_t t = root_toks[i];
                uint16_t nxt = diff[bytes[offs[t]]]
                    ? p.dfa.step_bytes(r, bytes + offs[t], offs[t + 1] - offs[t]) : r0_next[i];
                if (diff[bytes[offs[t]]]) {
                    bitsr[t >> 6] &= ~(1ULL << (t & 63u));
                    if (nxt < nr) bitsr[t >> 6] |= 1ULL << (t & 63u);
                }
                if (nxt >= nr && nxt != INVALID_STATE && p.closing_distance[nxt] != DIST_INF)
                    p.root_partial_edges.push_back({t, nxt, p.closing_distance[nxt]});
            }
            p.root_partial_offs[r + 1] = static_cast<uint32_t>(p.root_partial_edges.size());
        }
        for (uint16_t r = 0; r < nr; ++r)
            for (uint32_t eid : p.eos_ids)
                p.root_complete_bits[size_t(r) * p.bit_words + (eid >> 6)] |= 1ULL << (eid & 63u);
        return p;
    }

    template <typename Fn>
    inline bool for_each_valid(uint16_t st, uint32_t rem, Fn&& fn) const {
        if (st < dfa.num_roots) {
            const uint64_t* bits = root_complete_bits.data() + size_t(st) * bit_words;
            for (uint32_t w = 0; w < bit_words; ++w) {
                uint64_t m = bits[w];
                uint32_t base = w << 6;
                while (m) {
                    if (!fn(base + static_cast<uint32_t>(std::countr_zero(m)))) return false;
                    m &= m - 1ULL;
                }
            }
            for (uint32_t i = root_partial_offs[st]; i < root_partial_offs[st + 1]; ++i)
                if (root_partial_edges[i].dist <= rem && !fn(root_partial_edges[i].token)) return false;
        } else {
            const uint32_t m = st - dfa.num_roots;
            for (uint32_t i = mid_offs[m]; i < mid_offs[m + 1]; ++i)
                if (mid_edges[i].dist <= rem && !fn(mid_edges[i].token)) return false;
        }
        return true;
    }

    inline uint16_t advance_token(uint16_t st, uint32_t t) const noexcept {
        if (st >= dfa.num_states || t >= vocab_size) return INVALID_STATE;
        if (is_eos_flag[t]) return st < dfa.num_roots ? st : INVALID_STATE;
        if ((tok_types[t] != 1 && tok_types[t] != 6) || tok_offsets[t + 1] <= tok_offsets[t]) return INVALID_STATE;
        uint16_t nxt = dfa.step_bytes(st, tok_bytes.data() + tok_offsets[t], tok_offsets[t + 1] - tok_offsets[t]);
        return (nxt != INVALID_STATE && closing_distance[nxt] != DIST_INF) ? nxt : INVALID_STATE;
    }

    inline bool is_allowed(uint16_t st, uint32_t t, uint32_t rem) const noexcept {
        if (st >= dfa.num_states || t >= vocab_size) return false;
        if (st < dfa.num_roots) {
            if ((root_complete_bits[size_t(st) * bit_words + (t >> 6)] >> (t & 63u)) & 1ULL) return true;
            auto b = root_partial_edges.begin() + root_partial_offs[st];
            auto e = root_partial_edges.begin() + root_partial_offs[st + 1];
            auto it = std::lower_bound(b, e, t, [](const Edge& x, uint32_t k) { return x.token < k; });
            return it != e && it->token == t && it->dist <= rem;
        }
        uint32_t m = st - dfa.num_roots;
        auto b = mid_edges.begin() + mid_offs[m], e = mid_edges.begin() + mid_offs[m + 1];
        auto it = std::lower_bound(b, e, t, [](const Edge& x, uint32_t k) { return x.token < k; });
        return it != e && it->token == t && it->dist <= rem;
    }

    void fill_valid_bitset(uint16_t st, uint32_t rem, uint64_t* out) const noexcept {
        if (st >= dfa.num_states) { std::memset(out, 0, size_t(bit_words) * 8); return; }
        if (st < dfa.num_roots) {
            std::memcpy(out, root_complete_bits.data() + size_t(st) * bit_words, size_t(bit_words) * 8);
            for (uint32_t i = root_partial_offs[st]; i < root_partial_offs[st + 1]; ++i)
                if (root_partial_edges[i].dist <= rem)
                    out[root_partial_edges[i].token >> 6] |= 1ULL << (root_partial_edges[i].token & 63u);
        } else {
            std::memset(out, 0, size_t(bit_words) * 8);
            uint32_t m = st - dfa.num_roots;
            for (uint32_t i = mid_offs[m]; i < mid_offs[m + 1]; ++i)
                if (mid_edges[i].dist <= rem) out[mid_edges[i].token >> 6] |= 1ULL << (mid_edges[i].token & 63u);
        }
    }

    Status sample_greedy_scalar(const float* logits, uint16_t st, uint32_t rem, int32_t* out_tok) const noexcept {
        if (!logits || !out_tok || st >= dfa.num_states) return STATUS_INVALID_STATE;
        float bv = -std::numeric_limits<float>::infinity();
        uint32_t bt = vocab_size;
        bool ok = for_each_valid(st, rem, [&](uint32_t t) noexcept {
            float v = logits[t];
            if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) return false;
            if (!std::isinf(v) && (bt == vocab_size || v > bv || (v == bv && t < bt))) { bv = v; bt = t; }
            return true;
        });
        if (!ok) return STATUS_NON_FINITE;
        if (bt >= vocab_size) return STATUS_EMPTY_SUPPORT;
        *out_tok = static_cast<int32_t>(bt);
        return STATUS_OK;
    }

    // 2x-unrolled AVX2 branchless greedy sampler with fast ~0ULL full-word path!
    Status sample_greedy(const float* logits, uint16_t st, uint32_t rem, int32_t* out_tok) const noexcept {
        if (!logits || !out_tok || st >= dfa.num_states) return STATUS_INVALID_STATE;
#if defined(__AVX2__)
        if (st < dfa.num_roots) {
            float bv = -std::numeric_limits<float>::infinity();
            uint32_t bt = vocab_size;
            auto scalar_step = [&](uint32_t t) noexcept {
                float v = logits[t];
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) return false;
                if (!std::isinf(v) && (bt == vocab_size || v > bv || (v == bv && t < bt))) { bv = v; bt = t; }
                return true;
            };
            const uint64_t* bits = root_complete_bits.data() + size_t(st) * bit_words;
            const __m256 v_ninf = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
            const __m256 v_pinf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
            const __m256i v_bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            const __m256i v_step8 = _mm256_set1_epi32(8);
            const __m256i v_iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            __m256 v_best0 = v_ninf, v_best1 = v_ninf, v_bad = _mm256_setzero_ps();
            __m256i v_bidx0 = _mm256_set1_epi32(int32_t(vocab_size));
            __m256i v_bidx1 = v_bidx0;
            const uint32_t full_words = vocab_size >> 6;
            for (uint32_t w = 0; w < full_words; ++w) {
                uint64_t m = bits[w];
                if (!m) continue;
                const float* lp = logits + (size_t(w) << 6);
                __m256i idx = _mm256_add_epi32(_mm256_set1_epi32(int32_t(w << 6)), v_iota);
                if (m == ~0ULL) {
                    // Fast path: all 64 tokens valid -> zero bit-unpacking, 2x unrolled AVX2!
                    for (uint32_t g = 0; g < 8u; g += 2u) {
                        __m256 lv0 = _mm256_loadu_ps(lp + (g << 3));
                        __m256 lv1 = _mm256_loadu_ps(lp + ((g + 1u) << 3));
                        __m256 bad0 = _mm256_or_ps(_mm256_cmp_ps(lv0, lv0, _CMP_UNORD_Q), _mm256_cmp_ps(lv0, v_pinf, _CMP_EQ_OQ));
                        __m256 bad1 = _mm256_or_ps(_mm256_cmp_ps(lv1, lv1, _CMP_UNORD_Q), _mm256_cmp_ps(lv1, v_pinf, _CMP_EQ_OQ));
                        v_bad = _mm256_or_ps(v_bad, _mm256_or_ps(bad0, bad1));
                        __m256 gt0 = _mm256_cmp_ps(lv0, v_best0, _CMP_GT_OQ);
                        v_best0 = _mm256_blendv_ps(v_best0, lv0, gt0);
                        v_bidx0 = _mm256_blendv_epi8(v_bidx0, idx, _mm256_castps_si256(gt0));
                        idx = _mm256_add_epi32(idx, v_step8);
                        __m256 gt1 = _mm256_cmp_ps(lv1, v_best1, _CMP_GT_OQ);
                        v_best1 = _mm256_blendv_ps(v_best1, lv1, gt1);
                        v_bidx1 = _mm256_blendv_epi8(v_bidx1, idx, _mm256_castps_si256(gt1));
                        idx = _mm256_add_epi32(idx, v_step8);
                    }
                } else {
                    for (uint32_t g = 0; g < 8u; ++g) {
                        uint32_t byte = uint32_t((m >> (g << 3)) & 0xFFu);
                        if (byte) {
                            __m256 m_f = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int32_t(byte)), v_bit), v_bit));
                            __m256 lv = _mm256_loadu_ps(lp + (g << 3));
                            __m256 bad = _mm256_or_ps(_mm256_cmp_ps(lv, lv, _CMP_UNORD_Q), _mm256_cmp_ps(lv, v_pinf, _CMP_EQ_OQ));
                            v_bad = _mm256_or_ps(v_bad, _mm256_and_ps(m_f, bad));
                            __m256 mv = _mm256_blendv_ps(v_ninf, lv, m_f);
                            __m256 gt = _mm256_cmp_ps(mv, v_best0, _CMP_GT_OQ);
                            v_best0 = _mm256_blendv_ps(v_best0, mv, gt);
                            v_bidx0 = _mm256_blendv_epi8(v_bidx0, idx, _mm256_castps_si256(gt));
                        }
                        idx = _mm256_add_epi32(idx, v_step8);
                    }
                }
            }
            if (!_mm256_testz_si256(_mm256_castps_si256(v_bad), _mm256_castps_si256(v_bad))) return STATUS_NON_FINITE;
            alignas(32) float lv0[8], lv1[8]; alignas(32) int32_t li0[8], li1[8];
            _mm256_store_ps(lv0, v_best0); _mm256_store_si256(reinterpret_cast<__m256i*>(li0), v_bidx0);
            _mm256_store_ps(lv1, v_best1); _mm256_store_si256(reinterpret_cast<__m256i*>(li1), v_bidx1);
            for (int k = 0; k < 8; ++k) {
                uint32_t idx0 = uint32_t(li0[k]);
                if (idx0 < vocab_size && (bt == vocab_size || lv0[k] > bv || (lv0[k] == bv && idx0 < bt))) { bv = lv0[k]; bt = idx0; }
                uint32_t idx1 = uint32_t(li1[k]);
                if (idx1 < vocab_size && (bt == vocab_size || lv1[k] > bv || (lv1[k] == bv && idx1 < bt))) { bv = lv1[k]; bt = idx1; }
            }
            for (uint32_t w = full_words; w < bit_words; ++w) {
                uint64_t m = bits[w]; uint32_t base = w << 6;
                while (m) { if (!scalar_step(base + uint32_t(std::countr_zero(m)))) return STATUS_NON_FINITE; m &= m - 1ULL; }
            }
            for (uint32_t i = root_partial_offs[st]; i < root_partial_offs[st + 1]; ++i)
                if (root_partial_edges[i].dist <= rem && !scalar_step(root_partial_edges[i].token)) return STATUS_NON_FINITE;
            if (bt >= vocab_size) return STATUS_EMPTY_SUPPORT;
            *out_tok = int32_t(bt);
            return STATUS_OK;
        }
#endif
        return sample_greedy_scalar(logits, st, rem, out_tok);
    }

    // Mask-Triggered Native-Script Recovery (MTHR):
    // - Zero logit perturbation whenever max_forbidden <= max_valid (preserves HTTP/Python/API/μm untouched!).
    // - ONLY when a forbidden token (e.g. 累计/上来/事项/恋爱) WAS top argmax (max_forbidden > max_valid),
    //   applies bounded +mthr_delta to target-script tokens (Hangul/Cyrillic) to prevent awkward English fallback!
    Status sample_greedy_mthr(
        const float* logits, uint16_t st, uint32_t rem, float mthr_delta,
        int32_t* out_tok, int32_t* out_triggered) const noexcept
    {
        if (out_triggered) *out_triggered = 0;
        if (!logits || !out_tok || st >= dfa.num_states) return STATUS_INVALID_STATE;
        if (mthr_delta <= 0.0f || st >= dfa.num_roots)
            return sample_greedy(logits, st, rem, out_tok);

        int32_t base_tok = -1;
        Status base_st = sample_greedy(logits, st, rem, &base_tok);
        if (base_st != STATUS_OK) return base_st;
        float max_valid = logits[base_tok];

        // Check if ANY forbidden token beat max_valid (fast bitset-complement scan)
        bool triggered = false;
        const uint64_t* bits = root_complete_bits.data() + size_t(st) * bit_words;
        for (uint32_t w = 0; w < bit_words && !triggered; ++w) {
            uint64_t inv = ~bits[w];
            uint32_t base = w << 6;
            while (inv) {
                uint32_t t = base + static_cast<uint32_t>(std::countr_zero(inv));
                inv &= inv - 1ULL;
                if (t >= vocab_size) break;
                if ((tok_types[t] == 1 || tok_types[t] == 6) && !is_allowed(st, t, rem)) {
                    float v = logits[t];
                    if (std::isfinite(v) && v > max_valid) { triggered = true; break; }
                }
            }
        }
        if (!triggered) {
            *out_tok = base_tok;
            return STATUS_OK;
        }
        if (out_triggered) *out_triggered = 1;

        // Re-pick with +mthr_delta ONLY on target-script valid tokens (e.g. Hangul)!
        if (!std::isfinite(mthr_delta) || mthr_delta < 0.0f) return STATUS_NON_FINITE;
        const float fmax = std::numeric_limits<float>::max();
        float best_v = max_valid;
        uint32_t best_t = static_cast<uint32_t>(base_tok);
        for (uint32_t w = 0; w < bit_words; ++w) {
            uint64_t tm = bits[w] & target_script_bits[w];
            uint32_t base = w << 6;
            while (tm) {
                uint32_t t = base + static_cast<uint32_t>(std::countr_zero(tm));
                tm &= tm - 1ULL;
                if (t >= vocab_size) break;
                float v = logits[t];
                if (std::isfinite(v)) {
                    float adj = std::fmin(v + mthr_delta, fmax);
                    if (adj > best_v || (adj == best_v && t < best_t)) { best_v = adj; best_t = t; }
                }
            }
        }
        *out_tok = static_cast<int32_t>(best_t);
        return STATUS_OK;
    }

    Status speculative_verify_prob(
        uint16_t st, uint32_t rem, const float* target_logits, const float* draft_probs,
        uint32_t draft_tok, double u_acc, double u_res, int32_t* out_acc, int32_t* out_tok) const
    {
        if (!target_logits || !draft_probs || !out_acc || !out_tok || st >= dfa.num_states || draft_tok >= vocab_size)
            return STATUS_INVALID_STATE;
        if (!std::isfinite(u_acc) || u_acc < 0.0 || u_acc >= 1.0 ||
            !std::isfinite(u_res) || u_res < 0.0 || u_res >= 1.0)
            return STATUS_NON_FINITE;

        double qd = double(draft_probs[draft_tok]);
        if (!std::isfinite(qd) || qd < 0.0) return STATUS_NON_FINITE;

        std::vector<uint32_t> sup;
        double max_l = -std::numeric_limits<double>::infinity();
        bool ok = for_each_valid(st, rem, [&](uint32_t t) {
            float v = target_logits[t];
            float qv = draft_probs[t];
            if (std::isnan(v) || (std::isinf(v) && v > 0.0f) || !std::isfinite(qv) || qv < 0.0f) return false;
            if (!std::isinf(v)) { sup.push_back(t); max_l = std::max(max_l, double(v)); }
            return true;
        });
        if (!ok) return STATUS_NON_FINITE;
        if (sup.empty()) return STATUS_EMPTY_SUPPORT;

        std::vector<double> pm(sup.size());
        double z = 0.0, pd = 0.0;
        for (size_t i = 0; i < sup.size(); ++i) z += (pm[i] = std::exp(double(target_logits[sup[i]]) - max_l));
        if (!(z > 0.0) || !std::isfinite(z)) return STATUS_NON_FINITE;
        for (size_t i = 0; i < sup.size(); ++i) { pm[i] /= z; if (sup[i] == draft_tok) pd = pm[i]; }

        double acc_prob = (pd > 0.0 && qd > 0.0) ? std::min(1.0, pd / qd) : 0.0;
        if (u_acc < acc_prob) {
            *out_acc = 1; *out_tok = static_cast<int32_t>(draft_tok); return STATUS_OK;
        }

        *out_acc = 0;
        std::vector<double> r(sup.size());
        double rsum = 0.0;
        for (size_t i = 0; i < sup.size(); ++i)
            rsum += (r[i] = std::max(0.0, pm[i] - double(draft_probs[sup[i]])));

        const auto& dist = rsum > 0.0 ? r : pm;
        const double norm = rsum > 0.0 ? rsum : 1.0;
        double target = u_res * norm, acc = 0.0;
        int32_t last_pos = -1;
        for (size_t i = 0; i < sup.size(); ++i) {
            if (dist[i] <= 0.0) continue;
            last_pos = static_cast<int32_t>(sup[i]);
            acc += dist[i];
            if (acc > target) { *out_tok = last_pos; return STATUS_OK; }
        }
        if (last_pos >= 0) { *out_tok = last_pos; return STATUS_OK; }
        return STATUS_EMPTY_SUPPORT;
    }

    Status commit_tokens(uint16_t& st, const int32_t* chosen, int32_t n, uint32_t rem_before, int64_t& partials) const noexcept {
        if (st >= dfa.num_states || n < 0 || (n > 0 && !chosen)) return STATUS_INVALID_STATE;
        if (static_cast<uint32_t>(n) > rem_before) return STATUS_BUDGET_EXCEEDED;
        uint16_t cur = st; int64_t dp = 0;
        for (int32_t i = 0; i < n; ++i) {
            if (chosen[i] < 0 || static_cast<uint32_t>(chosen[i]) >= vocab_size) return STATUS_REJECTED_COMMIT;
            uint32_t tok = static_cast<uint32_t>(chosen[i]), rem_after = rem_before - static_cast<uint32_t>(i) - 1u;
            if (!is_allowed(cur, tok, rem_after)) return STATUS_REJECTED_COMMIT;
            if (is_eos_flag[tok]) {
                if (i + 1 != n) return STATUS_REJECTED_COMMIT;
                st = cur; partials += dp; return STATUS_OK;
            }
            cur = advance_token(cur, tok);
            if (cur == INVALID_STATE || closing_distance[cur] > rem_after) return STATUS_REJECTED_COMMIT;
            dp += (cur >= dfa.num_roots);
        }
        st = cur; partials += dp; return STATUS_OK;
    }

    size_t factored_mask_bytes() const noexcept {
        return (root_complete_bits.size() + target_script_bits.size()) * 8
             + (root_partial_offs.size() + mid_offs.size()) * 4
             + (root_partial_edges.size() + mid_edges.size()) * sizeof(Edge) + closing_distance.size() * 2
             + dfa.root_trans.size() * 512 + dfa.mid_trans.size() * 128;
    }

    size_t total_resident_bytes() const noexcept {
        return factored_mask_bytes() + tok_offsets.size() * 4 + tok_bytes.size() + tok_types.size()
             + is_eos_flag.size() + eos_ids.size() * 4;
    }

    // Complete self-contained little-endian serialization (v4 includes target_script_bits + FNV1a-64 checksum)
    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> buf;
        auto put = [&](const void* ptr, size_t n) {
            if (!n) return;
            const auto* b = static_cast<const uint8_t*>(ptr);
            buf.insert(buf.end(), b, b + n);
        };
        const char magic[8] = {'Q', '4', 'L', 'P', '\x04', '\x00', '\x00', '\x00'};
        uint32_t hdr32[6] = {
            vocab_size, uint32_t(eos_ids.size()), uint32_t(root_partial_edges.size()),
            uint32_t(mid_edges.size()), uint32_t(tok_bytes.size()), cont_token_count,
        };
        uint16_t hdr16[4] = {dfa.num_roots, dfa.num_states, max_closing_dist, 0};
        put(magic, 8); put(hdr32, sizeof(hdr32)); put(hdr16, sizeof(hdr16));
        put(eos_ids.data(), eos_ids.size() * 4);
        put(closing_distance.data(), closing_distance.size() * 2);
        for (const auto& row : dfa.root_trans) put(row.data(), 512);
        for (const auto& row : dfa.mid_trans) put(row.data(), 128);
        put(root_complete_bits.data(), root_complete_bits.size() * 8);
        put(target_script_bits.data(), target_script_bits.size() * 8);
        put(root_partial_offs.data(), root_partial_offs.size() * 4);
        put(root_partial_edges.data(), root_partial_edges.size() * sizeof(Edge));
        put(mid_offs.data(), mid_offs.size() * 4);
        put(mid_edges.data(), mid_edges.size() * sizeof(Edge));
        put(tok_offsets.data(), tok_offsets.size() * 4);
        put(tok_bytes.data(), tok_bytes.size());
        put(tok_types.data(), tok_types.size());
        uint64_t csum = 14695981039346656037ULL;
        for (uint8_t b : buf) csum = (csum ^ b) * 1099511628211ULL;
        put(&csum, sizeof(csum));
        return buf;
    }

    static CompiledPolicy deserialize(const uint8_t* data, size_t len) {
        constexpr size_t header_bytes = 40, checksum_bytes = 8;
        if (!data || len < header_bytes + checksum_bytes || len > MAX_Q4LP_BLOB_BYTES)
            throw std::invalid_argument("invalid Q4LP blob size");
        if (std::memcmp(data, "Q4LP\x04\x00\x00\x00", 8) != 0)
            throw std::invalid_argument("bad Q4LP magic");

        // Q4LP sections are packed and may be unaligned.
        auto read = [](const uint8_t* src, auto value) {
            std::memcpy(&value, src, sizeof(value));
            return value;
        };
        const uint32_t vocab = read(data + 8, uint32_t{});
        const uint32_t eos_n = read(data + 12, uint32_t{});
        const uint32_t rpe_n = read(data + 16, uint32_t{});
        const uint32_t me_n = read(data + 20, uint32_t{});
        const uint32_t tok_n = read(data + 24, uint32_t{});
        const uint32_t cont_n = read(data + 28, uint32_t{});
        const uint16_t roots = read(data + 32, uint16_t{});
        const uint16_t states = read(data + 34, uint16_t{});
        const uint16_t max_dist = read(data + 36, uint16_t{});
        if (vocab == 0 || vocab > MAX_Q4LP_VOCAB || eos_n == 0 || eos_n > vocab ||
            rpe_n > MAX_Q4LP_EDGES || me_n > MAX_Q4LP_EDGES || tok_n > MAX_Q4LP_TOK_BYTES ||
            cont_n > vocab || roots < 2 || roots > 4 || states < roots || states >= INVALID_STATE ||
            read(data + 38, uint16_t{}) != 0)
            throw std::invalid_argument("invalid Q4LP header");

        const uint32_t words = uint32_t((uint64_t(vocab) + 63) / 64);
        const uint32_t mids = states - roots;
        const size_t payload_len = len - checksum_bytes;
        size_t pos = header_bytes;
        auto section = [&](uint64_t count, size_t width) {
            // Check the product against the remaining payload before advancing.
            if (count > (payload_len - pos) / width)
                throw std::invalid_argument("truncated Q4LP section");
            const uint8_t* start = data + pos;
            pos += size_t(count) * width;
            return start;
        };
        const auto* eos = section(eos_n, 4);
        const auto* distances = section(states, 2);
        const auto* root_trans = section(roots, 512);
        const auto* mid_trans = section(mids, 128);
        const auto* root_bits = section(uint64_t(roots) * words, 8);
        const auto* target_bits = section(words, 8);
        const auto* root_offs = section(roots + 1, 4);
        const auto* root_edges = section(rpe_n, sizeof(Edge));
        const auto* mid_offs = section(mids + 1, 4);
        const auto* mid_edges = section(me_n, sizeof(Edge));
        const auto* token_offs = section(uint64_t(vocab) + 1, 4);
        const auto* token_bytes = section(tok_n, 1);
        const auto* types = section(vocab, 1);
        if (pos != payload_len) throw std::invalid_argument("trailing Q4LP bytes");

        uint64_t checksum = 14695981039346656037ULL;
        for (size_t i = 0; i < payload_len; ++i) checksum = (checksum ^ data[i]) * 1099511628211ULL;
        if (checksum != read(data + payload_len, uint64_t{}))
            throw std::invalid_argument("Q4LP checksum mismatch");

        uint32_t prev_eos = 0;
        for (uint32_t i = 0; i < eos_n; ++i) {
            const auto id = read(eos + size_t(i) * 4, uint32_t{});
            if (id >= vocab || (i != 0 && id <= prev_eos) || (types[id] != 3 && types[id] != 4))
                throw std::invalid_argument("invalid, unordered, or duplicate Q4LP EOS id");
            prev_eos = id;
        }
        for (uint16_t r = 0; r < roots; ++r)
            if (read(distances + size_t(r) * 2, uint16_t{}) != 0)
                throw std::invalid_argument("invalid Q4LP root closing distance");

        auto check_transitions = [&](const uint8_t* trans, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                const auto dst = read(trans + i * 2, uint16_t{});
                if (dst != INVALID_STATE && dst >= states)
                    throw std::invalid_argument("Q4LP transition state out of range");
            }
        };
        check_transitions(root_trans, size_t(roots) * 256);
        check_transitions(mid_trans, size_t(mids) * 64);

        const uint32_t tail = vocab % 64;
        if (tail != 0) {
            for (uint16_t r = 0; r < roots; ++r)
                if (read(root_bits + (size_t(r + 1) * words - 1) * 8, uint64_t{}) >> tail)
                    throw std::invalid_argument("non-zero Q4LP root bitset padding");
            if (read(target_bits + size_t(words - 1) * 8, uint64_t{}) >> tail)
                throw std::invalid_argument("non-zero Q4LP target bitset padding");
        }

        auto check_offsets = [&](const uint8_t* offs, uint32_t rows, uint32_t end) {
            if (read(offs, uint32_t{}) != 0 || read(offs + size_t(rows) * 4, uint32_t{}) != end)
                throw std::invalid_argument("invalid Q4LP offset endpoints");
            uint32_t prev = 0;
            for (uint32_t i = 1; i <= rows; ++i) {
                const auto offset = read(offs + size_t(i) * 4, uint32_t{});
                if (offset < prev || offset > end) throw std::invalid_argument("invalid Q4LP offset");
                prev = offset;
            }
        };
        check_offsets(root_offs, roots, rpe_n);
        check_offsets(mid_offs, mids, me_n);
        check_offsets(token_offs, vocab, tok_n);

        auto check_edges = [&](const uint8_t* offs, const uint8_t* edges, uint32_t rows, uint16_t min_next) {
            uint32_t start = 0;
            for (uint32_t s = 0; s < rows; ++s) {
                const auto end = read(offs + size_t(s + 1) * 4, uint32_t{});
                uint32_t prev_token = 0;
                for (uint32_t i = start; i < end; ++i) {
                    const auto edge = read(edges + size_t(i) * sizeof(Edge), Edge{});
                    if (edge.token >= vocab || edge.next < min_next || edge.next >= states ||
                        edge.dist == DIST_INF || edge.dist != read(distances + size_t(edge.next) * 2, uint16_t{}) ||
                        (i != start && edge.token <= prev_token))
                        throw std::invalid_argument("invalid or unordered Q4LP edge");
                    prev_token = edge.token;
                }
                start = end;
            }
        };
        check_edges(root_offs, root_edges, roots, roots);
        check_edges(mid_offs, mid_edges, mids, 0);

        // Allocate only after validating every section and index in the blob.
        CompiledPolicy p;
        p.vocab_size = vocab;
        p.bit_words = words;
        p.cont_token_count = cont_n;
        p.dfa.num_roots = roots;
        p.dfa.num_states = states;
        p.max_closing_dist = max_dist;
        auto copy = [](auto& dst, const uint8_t* src, size_t count) {
            dst.resize(count);
            if (count != 0) std::memcpy(dst.data(), src, count * sizeof(dst[0]));
        };
        copy(p.eos_ids, eos, eos_n);
        p.is_eos_flag.assign(vocab, 0);
        for (uint32_t id : p.eos_ids) p.is_eos_flag[id] = 1;
        copy(p.closing_distance, distances, states);
        copy(p.dfa.root_trans, root_trans, roots);
        copy(p.dfa.mid_trans, mid_trans, mids);
        copy(p.root_complete_bits, root_bits, size_t(roots) * words);
        copy(p.target_script_bits, target_bits, words);
        copy(p.root_partial_offs, root_offs, roots + 1);
        copy(p.root_partial_edges, root_edges, rpe_n);
        copy(p.mid_offs, mid_offs, mids + 1);
        copy(p.mid_edges, mid_edges, me_n);
        copy(p.tok_offsets, token_offs, size_t(vocab) + 1);
        copy(p.tok_bytes, token_bytes, tok_n);
        copy(p.tok_types, types, vocab);
        return p;
    }
};

}  // namespace qwen4::policy
