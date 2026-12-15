// Deterministic C++20 Strata 0.1.75.1 - 0.1.77 pipeline + CH_TOOL (spec=6) harness:
// Proves:
// 1. Post-sampling STRATA_FOLLOW forced substitution is rejected by commit_barrier BEFORE KV/stdout.
// 2. CH_TOOL (<tool_call>...</tool_call>) allows foreign scripts (Han/Cyrl/Kana) inside tool arguments,
//    suppresses MTHR on TOOL rows (no_mthr_mask), blocks EOS & nested <tool_call> inside TOOL,
//    forces </tool_call> on final budget token, and immediately re-enables VIS root-0 mask on the first token after </tool_call>.
// 3. Speculative spec=6 window handles rejected draft opener without mutating committed channel, and OOM narrow-window retry.
#include "../native/qwen4_strata_bridge.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

using namespace qwen4::policy;
using namespace qwen4::strata_bridge;

static int fail(const char* msg) {
    std::fprintf(stderr, "HARNESS FAIL: %s\n", msg);
    return 1;
}

int main(int argc, char** argv) {
    if (argc == 3) {
        try {
            (void)load_policy_file(argv[1], 3, argv[2]);
            return 0;
        } catch (const std::exception& ex) {
            return fail(ex.what());
        }
    }
    // Mini vocabulary:
    // 0='a', 1='한'(ed 95 9c), 2='三'(e4 b8 89 - Han), 3='А'(d0 90 - Cyrl), 4=EOS,
    // 5='<tool_call>', 6='</tool_call>'
    std::vector<std::string> toks = {"a", "\xed\x95\x9c", "\xe4\xb8\x89", "\xd0\x90", "<|im_end|>", "<tool_call>", "</tool_call>"};
    std::vector<uint32_t> offs = {0};
    std::vector<uint8_t> bytes;
    for (const auto& s : toks) {
        bytes.insert(bytes.end(), s.begin(), s.end());
        offs.push_back(uint32_t(bytes.size()));
    }
    std::vector<uint8_t> types = {1, 1, 1, 1, 3, 4, 4};
    uint32_t eos[] = {4};

    // Korean-like cp_class: allow ASCII 'a', Hangul '한' (U+D55C); forbid Han '三' & Cyrl 'А'
    std::vector<uint8_t> cp_cls(0x110000, CP_FORBIDDEN);
    cp_cls['a'] = CP_BASE_GENERAL;
    cp_cls[0xD55C] = CP_BASE_GENERAL;

    CompiledPolicy orig = CompiledPolicy::compile(
        ByteDfa::build(cp_cls.data(), 2), 7, offs.data(), bytes.data(), types.data(), eos, 1);

    // 1. Round-trip serialize -> deserialize + checksum tamper test
    auto blob = orig.serialize();
    CompiledPolicy pol = CompiledPolicy::deserialize(blob.data(), blob.size());
    auto tampered = blob;
    tampered[20] ^= 0xFFu;
    bool caught_tamper = false;
    try { (void) CompiledPolicy::deserialize(tampered.data(), tampered.size()); }
    catch (...) { caught_tamper = true; }
    if (!caught_tamper) return fail("corrupted blob checksum not rejected");

    // Simulated Strata pipeline2 state: KV length + stdout output buffer
    int64_t kv_len = 10;
    std::vector<int32_t> stdout_emitted;
    uint16_t state = 0;
    int64_t partials = 0;

    auto run_pipeline_step = [&](const float* logits, int32_t forced_follow_tok, int64_t produced_n, int64_t max_new) -> Status {
        int32_t draft[1] = {0};
        ActiveWindow win = preview_window(pol, state, draft, 1, false, produced_n, max_new);
        WindowScope scope(&win);
        int32_t outp[1] = {-99};
        Status s_sample = mask_and_sample_greedy_window(*active_window, logits, 1, outp);
        if (s_sample != STATUS_OK) return s_sample;
        if (forced_follow_tok >= 0) outp[0] = forced_follow_tok;
        Status s_bar = commit_barrier(pol, state, outp, 1, produced_n, max_new, partials);
        if (s_bar != STATUS_OK) return s_bar;
        kv_len += 1;
        stdout_emitted.push_back(outp[0]);
        return STATUS_OK;
    };

    // Case A: VIS blocks Han '三' (100.0) & Cyrl 'А' (90.0), picks '한' (5.0)
    float logits_a[7] = {1.0f, 5.0f, 100.0f, 90.0f, 0.0f, -10.0f, -10.0f};
    if (run_pipeline_step(logits_a, -1, 0, 8) != STATUS_OK) return fail("valid masked step failed");
    if (kv_len != 11 || stdout_emitted.size() != 1 || stdout_emitted[0] != 1)
        return fail("valid step did not commit '한'");

    // Case B: STRATA_FOLLOW forces Han '三' (tok=2) AFTER sampling -> rejected before KV/stdout!
    if (run_pipeline_step(logits_a, 2, 1, 8) != STATUS_REJECTED_COMMIT || kv_len != 11 || stdout_emitted.size() != 1)
        return fail("STRATA_FOLLOW Han override was not rejected");

    // Case C: STRATA_FOLLOW forces Cyrillic 'А' (tok=3) AFTER sampling -> rejected!
    if (run_pipeline_step(logits_a, 3, 1, 8) != STATUS_REJECTED_COMMIT || kv_len != 11 || stdout_emitted.size() != 1)
        return fail("STRATA_FOLLOW Cyrillic override leaked");

    // Case D: Empty support (-inf) & NaN logits -> rejected cleanly
    float logits_empty[7] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                             10.0f, 10.0f, -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    if (run_pipeline_step(logits_empty, -1, 1, 8) != STATUS_EMPTY_SUPPORT)
        return fail("empty support did not fail cleanly");

    float logits_nan[7] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (run_pipeline_step(logits_nan, -1, 1, 8) != STATUS_NON_FINITE)
        return fail("NaN logits did not fail cleanly");

    // Case E: Trailing forbidden token after EOS [EOS, Han] -> rejected!
    int32_t eos_trailing[2] = {4, 2};
    if (commit_barrier(pol, state, eos_trailing, 2, 1, 8, partials) != STATUS_REJECTED_COMMIT)
        return fail("trailing token after EOS was accepted");

    // ===== Phase 2: CH_TOOL spec=6 channel separation invariants =====
    ToolTokens tool{};
    if (!parse_lang_tool("5,6", 7, tool) || !tool.enabled()) return fail("parse_lang_tool failed");
    if (parse_lang_tool("5,5", 7, tool) || parse_lang_tool("5,99", 7, tool)) return fail("invalid lang_tool accepted");
    parse_lang_tool("5,6", 7, tool);
    std::vector<uint32_t> extra = {5, 6};

    uint16_t st = 0;
    Channel ch = CHAN_VIS;
    int64_t p2 = 0;

    // Case F (spec=6 crossing open & close):
    // draft[0]=ignored, draft[1]=<tool_call>(5), draft[2]=Han(2), draft[3]=Cyrl(3), draft[4]=</tool_call>(6), draft[5]='한'(1)
    int32_t draft6[6] = {1, 5, 2, 3, 6, 1};
    ActiveWindow w6 = preview_window(pol, st, ch, draft6, 6, false, 0, 32, 2.0f, &extra, 0.5f, nullptr, tool);
    if (w6.chans[0] != CHAN_VIS || w6.chans[1] != CHAN_TOOL || w6.chans[2] != CHAN_TOOL ||
        w6.chans[3] != CHAN_TOOL || w6.chans[4] != CHAN_VIS || w6.chans[5] != CHAN_VIS)
        return fail("spec=6 preview_window channel transitions wrong");

    // Verify prepare_window_slots shares 1 scratch slot for TOOL rows & sets no_mthr_mask on rows 1,2,3 ONLY!
    int slots[16] = {};
    std::vector<uint32_t> custom;
    int n_custom = 0;
    uint16_t no_mthr = 0;
    prepare_window_slots(w6, slots, custom, n_custom, no_mthr);
    if (no_mthr != ((1u << 1) | (1u << 2) | (1u << 3)))
        return fail("no_mthr_mask mismatch for spec=6 TOOL rows");
    if (n_custom != 1 || slots[1] != 4 || slots[2] != 4 || slots[3] != 4)
        return fail("TOOL rows did not share single scratch slot");
    if (slots[0] >= 4 || slots[4] >= 4 || slots[5] >= 4)
        return fail("VIS rows did not stay on L2 root slots");

    // Verify greedy_fast_path_all_valid agrees with TOOL/VIS rules:
    // Row 1 (TOOL): Han(2) allowed; Row 2 (TOOL): Cyrl(3) allowed; Row 3 (TOOL): </tool_call>(6) allowed;
    // Row 4 (VIS immediately after </tool_call>!): Han(2) MUST BE REJECTED!
    int32_t hout_ok[6]  = {5, 2, 3, 6, 1, 1};
    int32_t hout_bad[6] = {5, 2, 3, 6, 2, 1};  // Han on row 4 (first VIS token after </tool_call>)!
    int32_t hout_eos[6] = {5, 4, 3, 6, 1, 1};  // EOS inside TOOL on row 1!
    if (!greedy_fast_path_all_valid(w6, hout_ok, 6)) return fail("greedy_fast_path rejected valid TOOL->VIS sequence");
    if (greedy_fast_path_all_valid(w6, hout_bad, 6)) return fail("greedy_fast_path allowed Han on first VIS token after </tool_call>");
    if (greedy_fast_path_all_valid(w6, hout_eos, 6)) return fail("greedy_fast_path allowed EOS inside CH_TOOL");

    // Case G (Rejected draft opener): draft proposed <tool_call> at row 1, but verifier only accepted row 0='한'(1)!
    // Committed channel MUST remain CHAN_VIS!
    int32_t accepted_vis[1] = {1};
    if (commit_barrier(pol, st, ch, accepted_vis, 1, 0, 32, p2, &extra, tool) != STATUS_OK || ch != CHAN_VIS)
        return fail("rejected draft opener corrupted committed channel");

    // Case H (Full TOOL round-trip commit): [<tool_call>, Han, Cyrl, </tool_call>, '한'] commits cleanly and ends in CHAN_VIS!
    int32_t seq_ok[5] = {5, 2, 3, 6, 1};
    if (commit_barrier(pol, st, ch, seq_ok, 5, 1, 32, p2, &extra, tool) != STATUS_OK || ch != CHAN_VIS)
        return fail("valid TOOL->VIS round-trip rejected by commit_barrier");

    // Case I: First visible token after </tool_call> is Han(2) -> MUST be rejected!
    uint16_t st_i = 0; Channel ch_i = CHAN_VIS; int64_t p_i = 0;
    int32_t seq_leak[5] = {5, 2, 3, 6, 2};
    if (commit_barrier(pol, st_i, ch_i, seq_leak, 5, 1, 32, p_i, &extra, tool) != STATUS_REJECTED_COMMIT)
        return fail("Han immediately after </tool_call> was not rejected");

    // Case J: Unclosed TOOL + EOS -> MUST be rejected!
    uint16_t st_j = 0; Channel ch_j = CHAN_VIS; int64_t p_j = 0;
    int32_t seq_eos_tool[3] = {5, 2, 4};
    if (commit_barrier(pol, st_j, ch_j, seq_eos_tool, 3, 1, 32, p_j, &extra, tool) != STATUS_REJECTED_COMMIT)
        return fail("EOS inside unclosed CH_TOOL was not rejected");

    // Case K: Final budget token (rem == 0) inside CH_TOOL ONLY allows </tool_call> (6), blocks Han(2)!
    uint16_t st_k = 0; Channel ch_k = CHAN_TOOL; int64_t p_k = 0;
    int32_t draft_last[1] = {2};
    ActiveWindow w_last = preview_window(pol, st_k, ch_k, draft_last, 1, false, 7, 8, 2.0f, &extra, 0.5f, nullptr, tool);
    int32_t picked_last[1] = {-1};
    float logits_last[7] = {10.0f, 10.0f, 100.0f, 100.0f, 100.0f, 100.0f, 1.0f};
    if (mask_and_sample_greedy_window(w_last, logits_last, 1, picked_last) != STATUS_OK || picked_last[0] != 6)
        return fail("final budget token inside CH_TOOL did not force </tool_call>");
    if (commit_barrier(pol, st_k, ch_k, picked_last, 1, 7, 8, p_k, &extra, tool) != STATUS_OK || ch_k != CHAN_VIS)
        return fail("final budget </tool_call> commit failed");

    // Case L: OOM narrow-window retry (rebuild from committed state with smaller T=2) matches committed state!
    ActiveWindow w_narrow = preview_window(pol, st, ch, draft6, 2, false, 6, 32, 2.0f, &extra, 0.5f, nullptr, tool);
    if (w_narrow.states.size() != 2 || w_narrow.chans[0] != CHAN_VIS || w_narrow.chans[1] != CHAN_TOOL)
        return fail("OOM narrow-window retry rebuild mismatch");

    // ===== Phase 3: Simplified CHAN_THINK + Protected CH_TOOL + Forward Turn Channel + Strict extra_allow + MTHR saturation =====
    // Extended vocab with <think>(7), </think>(8), split UTF-8 bytes for Han '原'(e5 8e 9f): b0(9)=0xe5, b1(10)=0x8e, b2(11)=0x9f,
    // turn marker <|im_start|>(12), partial Latin lead 0xc4(13), and complete Han '漢'(14)
    std::vector<std::string> toks2 = {
        "a", "\xed\x95\x9c", "\xe4\xb8\x89", "\xd0\x90", "<|im_end|>",
        "<tool_call>", "</tool_call>", "<think>", "</think>",
        std::string(1, char(0xe5)), std::string(1, char(0x8e)), std::string(1, char(0x9f)),
        "<|im_start|>", std::string(1, char(0xc4)), "\xe6\xbc\xa2",
    };
    std::vector<uint32_t> offs2 = {0};
    std::vector<uint8_t> bytes2;
    for (const auto& s : toks2) {
        bytes2.insert(bytes2.end(), s.begin(), s.end());
        offs2.push_back(uint32_t(bytes2.size()));
    }
    std::vector<uint8_t> types2 = {1, 1, 1, 1, 3, 4, 4, 4, 4, 6, 6, 6, 3, 6, 1};
    uint32_t eos2[] = {4};
    CompiledPolicy pol2 = CompiledPolicy::compile(
        ByteDfa::build(cp_cls.data(), 2), uint32_t(toks2.size()), offs2.data(), bytes2.data(), types2.data(), eos2, 1);

    ToolTokens tool2{};
    if (!parse_lang_tool("5,6", pol2.vocab_size, tool2) || tool2.protect_body) return fail("parse_lang_tool passthrough failed");
    ToolTokens tool2_prot{};
    if (!parse_lang_tool("5,6,1", pol2.vocab_size, tool2_prot) || !tool2_prot.protect_body) return fail("parse_lang_tool protected failed");
    ToolTokens tool2_bad{};
    if (parse_lang_tool("5,6,2", pol2.vocab_size, tool2_bad)) return fail("parse_lang_tool accepted invalid protect flag 2");

    ThinkConfig think2{};
    bool start_in_think = false;
    if (!parse_lang_think("7,8,1", pol2.vocab_size, think2, start_in_think) || !think2.enabled() || !start_in_think)
        return fail("parse_lang_think failed");
    // Retired non-zero min_vis / allow_tool / allow_eos MUST be rejected fail-closed!
    if (parse_lang_think("7,8,1,1,0,0", pol2.vocab_size, think2, start_in_think) ||
        parse_lang_think("7,8,1,0,1,0", pol2.vocab_size, think2, start_in_think) ||
        parse_lang_think("7,8,1,0,0,1", pol2.vocab_size, think2, start_in_think))
        return fail("parse_lang_think accepted retired non-zero options");
    parse_lang_think("7,8,1", pol2.vocab_size, think2, start_in_think);

    // Forward per-turn channel detection:
    // 1. Stale unclosed <think> in PRIOR turn before <|im_start|>(12) MUST NOT pollute current turn!
    int64_t stale_prior[5] = {12, 7, 1, 12, 0};
    if (detect_turn_initial_channel(stale_prior, 5, tool2, think2, 12).chan != CHAN_VIS)
        return fail("stale prior-turn <think> polluted current turn");
    // 2. Forced <tool_call> in current turn -> CHAN_TOOL (both with think enabled AND TOOL-only!)
    int64_t forced_tool[5] = {12, 7, 8, 5, 0};
    if (detect_turn_initial_channel(forced_tool, 5, tool2, think2, 12).chan != CHAN_TOOL)
        return fail("forced <tool_call> not detected as CHAN_TOOL");
    int64_t tool_only_forced[3] = {12, 5, 0};
    if (detect_turn_initial_channel(tool_only_forced, 3, tool2, ThinkConfig{}, 12).chan != CHAN_TOOL)
        return fail("TOOL-only forced <tool_call> not detected as CHAN_TOOL");
    // 3. Wrap-up 2nd pass (<think> ... </think>) -> CHAN_VIS; 1st pass (<think> ...) -> CHAN_THINK
    int64_t pass1_ids[4] = {12, 7, 0, 2};
    int64_t pass2_ids[5] = {12, 7, 0, 2, 8};
    if (detect_turn_initial_channel(pass1_ids, 4, tool2, think2, 12).chan != CHAN_THINK ||
        detect_turn_initial_channel(pass2_ids, 5, tool2, think2, 12).chan != CHAN_VIS)
        return fail("multi-pass detect_turn_initial_channel mismatch");

    // Strict extra_allow validation: rejects partial BYTE 0xC4(13), continuation 0x8E(10), control <tool_call>(5)/<think>(7), EOS(4); keeps complete UTF-8 '漢'(14)!
    std::vector<uint32_t> extra2;
    parse_lang_allow_checked("4,5,7,10,13,14", pol2, extra2, tool2, think2);
    if (extra2.size() != 1 || extra2[0] != 14u)
        return fail("parse_lang_allow_checked did not filter to complete non-control UTF-8 tokens only");

    // Case M1: UTF-8 boundary guard inside CHAN_THINK (partial 0xe5 blocks </think> until 0x8e 0x9f complete!)
    {
        ChannelState cs{0, CHAN_THINK, UTF8_ST_ROOT};
        int64_t p_m = 0;
        int32_t bad_close[2] = {9, 8};  // 0xe5 then </think> -> MUST reject!
        if (commit_barrier(pol2, cs, bad_close, 2, 0, 16, p_m, &extra2, tool2, think2) != STATUS_REJECTED_COMMIT)
            return fail("CHAN_THINK allowed </think> mid-UTF-8 sequence");
        if (cs.chan != CHAN_THINK || cs.think_utf8_state != UTF8_ST_ROOT)
            return fail("rejected mid-UTF-8 commit mutated ChannelState");

        int32_t ok_utf8_close[5] = {9, 10, 11, 8, 1};  // 0xe5 0x8e 0x9f </think> '한' -> MUST succeed!
        if (commit_barrier(pol2, cs, ok_utf8_close, 5, 0, 16, p_m, &extra2, tool2, think2) != STATUS_OK ||
            cs.chan != CHAN_VIS || cs.think_utf8_state != UTF8_ST_ROOT)
            return fail("valid split-UTF-8 CHAN_THINK -> CHAN_VIS transition rejected");
    }

    // Case M2: Simplified CHAN_THINK UTF-8 completion budget (engine owns reasoning budget; policy ensures UTF-8 scalar completion only)
    {
        ChannelState cs{0, CHAN_THINK, UTF8_ST_ROOT};
        int64_t p_r = 0;
        // With max_new=2, starting 3-byte 0xe5(9) requires 2 more tokens (rem_after=1 < 2) -> MUST be rejected!
        int32_t partial_start[1] = {9};
        if (commit_barrier(pol2, cs, partial_start, 1, 0, 2, p_r, &extra2, tool2, think2) != STATUS_REJECTED_COMMIT)
            return fail("CHAN_THINK allowed 3-byte UTF-8 start without enough budget to complete scalar");
        // Complete Han(2) at rem_after=1 succeeds, and EOS inside THINK is still blocked!
        int32_t han_tok[1] = {2};
        if (commit_barrier(pol2, cs, han_tok, 1, 0, 2, p_r, &extra2, tool2, think2) != STATUS_OK)
            return fail("CHAN_THINK rejected valid complete UTF-8 Han token");
        int32_t eos_tok[1] = {4};
        if (commit_barrier(pol2, cs, eos_tok, 1, 1, 2, p_r, &extra2, tool2, think2) != STATUS_REJECTED_COMMIT)
            return fail("CHAN_THINK allowed EOS");
        // Nested <tool_call>(5) inside CHAN_THINK is blocked in v0.1!
        int32_t nested_tool[1] = {5};
        if (commit_barrier(pol2, cs, nested_tool, 1, 1, 4, p_r, &extra2, tool2, think2) != STATUS_REJECTED_COMMIT)
            return fail("CHAN_THINK allowed retired nested <tool_call>");
    }

    // Case M3: Protected CH_TOOL (tool_policy=ascii_plus_target): blocks Han/Cyrl inside TOOL, allows ASCII/'한', allows </tool_call> at ROOT, MTHR suppressed, no passthrough cache leak!
    {
        ChannelState cs{0, CHAN_VIS, UTF8_ST_ROOT};
        int64_t p_t = 0;
        // [<tool_call>(5), 'a'(0), '한'(1), </tool_call>(6), '한'(1)] -> MUST succeed!
        int32_t ok_prot[5] = {5, 0, 1, 6, 1};
        if (commit_barrier(pol2, cs, ok_prot, 5, 0, 16, p_t, &extra2, tool2_prot, think2) != STATUS_OK || cs.chan != CHAN_VIS)
            return fail("protected CH_TOOL rejected valid ASCII+Hangul tool body");
        // Han(2) inside protected CH_TOOL -> MUST reject!
        ChannelState cs_b{0, CHAN_TOOL, UTF8_ST_ROOT};
        int32_t bad_han[1] = {2};
        if (commit_barrier(pol2, cs_b, bad_han, 1, 1, 16, p_t, &extra2, tool2_prot, think2) != STATUS_REJECTED_COMMIT)
            return fail("protected CH_TOOL allowed forbidden Han inside tool body");
        // extra_allow('漢'=14) MUST NOT apply inside protected CH_TOOL!
        int32_t bad_ea[1] = {14};
        if (commit_barrier(pol2, cs_b, bad_ea, 1, 1, 16, p_t, &extra2, tool2_prot, think2) != STATUS_REJECTED_COMMIT)
            return fail("protected CH_TOOL allowed extra_allow inside tool body");
        // Verify prepare_window_slots sets no_mthr_mask & fill_row_mask64 blocks Han(2) while allowing '한'(1) and </tool_call>(6)
        int32_t d_pt[2] = {0, 1};
        ActiveWindow w_pt = preview_window(pol2, cs_b, d_pt, 2, false, 1, 16, 4.0f, &extra2, 0.5f, nullptr, tool2_prot, think2);
        int sl_pt[16] = {};
        std::vector<uint32_t> cu_pt;
        int nc_pt = 0;
        uint16_t nm_pt = 0;
        prepare_window_slots(w_pt, sl_pt, cu_pt, nc_pt, nm_pt);
        if (nm_pt != ((1u << 0) | (1u << 1)))
            return fail("protected CH_TOOL did not suppress MTHR");
        std::vector<float> lg_pt(2 * pol2.vocab_size, -5.0f);
        lg_pt[2] = 100.0f; lg_pt[14] = 90.0f; lg_pt[1] = 2.0f; lg_pt[0] = 3.0f;  // Han & extra_allow blocked, picks 'a'(0) without MTHR boost on '한'(1)!
        lg_pt[pol2.vocab_size + 6] = 10.0f;
        int32_t out_pt[2] = {};
        if (mask_and_sample_greedy_window(w_pt, lg_pt.data(), 2, out_pt) != STATUS_OK || out_pt[0] != 0 || out_pt[1] != 6)
            return fail("protected CH_TOOL greedy sampling leaked forbidden token or fired MTHR");
    }

    // Case N: DFlash2 spec=6 crossing </think> -> bit-exact parity with non-speculative greedy + rejected </think> keeps CHAN_THINK!
    {
        ChannelState cs_spec{0, CHAN_THINK, UTF8_ST_ROOT};
        ChannelState cs_seq  = cs_spec;
        int64_t p_spec = 0, p_seq = 0;
        int32_t draft_t[6] = {0, 2, 8, 1, 0, 1};
        ActiveWindow wt = preview_window(pol2, cs_spec, draft_t, 6, false, 0, 16, 4.0f, &extra2, 0.5f, nullptr, tool2, think2);
        if (wt.chans[0] != CHAN_THINK || wt.chans[1] != CHAN_THINK || wt.chans[2] != CHAN_VIS || wt.chans[3] != CHAN_VIS)
            return fail("DFlash2 spec=6 </think> channel transition wrong");

        int slots_t[16] = {};
        std::vector<uint32_t> custom_t;
        int n_custom_t = 0;
        uint16_t no_mthr_t = 0;
        prepare_window_slots(wt, slots_t, custom_t, n_custom_t, no_mthr_t);
        if (no_mthr_t != ((1u << 0) | (1u << 1)))
            return fail("DFlash2 no_mthr_mask did not restrict to THINK rows 0..1");

        const size_t V2 = pol2.vocab_size;
        std::vector<float> logits_spec(6 * V2, -5.0f);
        auto set_row = [&](int r, int best_tok, float v1, int alt_tok, float v2) {
            logits_spec[size_t(r) * V2 + size_t(best_tok)] = v1;
            logits_spec[size_t(r) * V2 + size_t(alt_tok)] = v2;
        };
        set_row(0, 2, 10.0f, 1, 2.0f);    // THINK: picks Han(2)
        set_row(1, 8, 10.0f, 2, 2.0f);    // THINK: picks </think>(8)
        set_row(2, 2, 100.0f, 1, 3.0f);   // VIS immediately after </think>: Han(2) MUST be blocked -> picks '한'(1)!
        set_row(3, 0, 5.0f, 2, 50.0f);    // VIS: picks 'a'(0)
        set_row(4, 1, 5.0f, 3, 50.0f);    // VIS: picks '한'(1)
        set_row(5, 4, 5.0f, 2, 50.0f);    // VIS: EOS(4) allowed!

        int32_t out_spec[6] = {};
        if (mask_and_sample_greedy_window(wt, logits_spec.data(), 6, out_spec) != STATUS_OK)
            return fail("DFlash2 spec=6 greedy window failed");
        if (out_spec[0] != 2 || out_spec[1] != 8 || out_spec[2] != 1)
            return fail("DFlash2 row immediately after </think> failed to enforce CHAN_VIS");

        for (int step = 0; step < 6; ++step) {
            int32_t d1[1] = {0};
            ActiveWindow ws = preview_window(pol2, cs_seq, d1, 1, false, step, 16, 4.0f, &extra2, 0.5f, nullptr, tool2, think2);
            int32_t pick_s[1] = {-1};
            if (mask_and_sample_greedy_window(ws, logits_spec.data() + size_t(step) * V2, 1, pick_s) != STATUS_OK)
                return fail("non-speculative greedy step failed");
            if (pick_s[0] != out_spec[step])
                return fail("DFlash2 spec=6 diverged from non-speculative greedy");
            if (commit_barrier(pol2, cs_seq, pick_s, 1, step, 16, p_seq, &extra2, tool2, think2) != STATUS_OK)
                return fail("non-speculative commit failed");
        }
        ChannelState cs_rej{0, CHAN_THINK, UTF8_ST_ROOT};
        int64_t p_rej = 0;
        if (commit_barrier(pol2, cs_rej, out_spec, 1, 0, 16, p_rej, &extra2, tool2, think2) != STATUS_OK ||
            cs_rej.chan != CHAN_THINK)
            return fail("rejected </think> corrupted committed CHAN_THINK state");
        if (commit_barrier(pol2, cs_spec, out_spec, 6, 0, 16, p_spec, &extra2, tool2, think2) != STATUS_OK ||
            cs_spec.chan != cs_seq.chan || cs_spec.dfa_state != cs_seq.dfa_state ||
            cs_spec.think_utf8_state != cs_seq.think_utf8_state)
            return fail("DFlash2 spec=6 final committed state mismatched non-speculative greedy");
    }

    // Case O: 8-thread concurrent cache stress (eviction + shared_ptr ownership safety)
    {
        std::vector<std::thread> threads;
        bool thread_err = false;
        std::mutex err_mu;
        for (int tid = 0; tid < 8; ++tid) {
            threads.emplace_back([&, tid]() {
                for (int iter = 0; iter < 120; ++iter) {
                    std::vector<uint32_t> ea = {14u};
                    auto rm = get_root_full_masks_u32(pol2, &ea, tool2, think2);
                    auto tm = get_tool_full_mask_u32(pol2, tool2, think2);
                    auto th = get_think_utf8_tables(pol2, tool2, think2);
                    if (!rm || rm->empty() || !tm || tm->empty() || !th || th->root_complete_bits.empty()) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        thread_err = true;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        if (thread_err) return fail("concurrent cache stress failed");
    }

    // Case P: Regression checks for strict extra_allow (rejects lone 0xC4), bad_rows_mask, MTHR float32 saturation, normal_byte_bits
    {
        // Even if caller bypasses parse_lang_allow_checked with lone 0xC4(13), step_channel_state MUST reject it!
        ChannelState cs_x{0, CHAN_VIS, UTF8_ST_ROOT};
        int64_t p_x = 0;
        std::vector<uint32_t> bad_ea = {13u};
        int32_t c4_tok[1] = {13};
        if (commit_barrier(pol2, cs_x, c4_tok, 1, 0, 8, p_x, &bad_ea, ToolTokens{}, think2) != STATUS_REJECTED_COMMIT)
            return fail("lone partial BYTE 0xC4 in extra_allow was not rejected");

        // MTHR float32 saturation counterexample: v=nextafterf(FLT_MAX,0), delta=3*2^103 -> saturates to FLT_MAX (finite, picks '한')
        const float fmax = std::numeric_limits<float>::max();
        const float v_edge = std::nextafter(fmax, 0.0f);
        const float delta = std::ldexp(3.0f, 103);
        std::vector<float> lg_mthr(pol2.vocab_size, -10.0f);
        lg_mthr[1] = v_edge;
        lg_mthr[2] = fmax;
        ChannelState cs_m{0, CHAN_VIS, UTF8_ST_ROOT};
        int32_t d_m[1] = {0};
        ActiveWindow wm = preview_window(pol2, cs_m, d_m, 1, false, 0, 8, delta, nullptr, 0.0f);
        int32_t pm[1] = {-1};
        if (mask_and_sample_greedy_window(wm, lg_mthr.data(), 1, pm) != STATUS_OK || pm[0] != 1)
            return fail("MTHR float32 saturation counterexample failed");

        // P1-2 STRATA_FOLLOW sentinel overwrite: even if outp[1] was overwritten with valid '한'(1), bad_rows_mask bit 1 rejects!
        ChannelState cs_sf{0, CHAN_VIS, UTF8_ST_ROOT};
        int64_t p_sf = 0;
        int32_t ok_pair[2] = {1, 1};
        if (commit_barrier(pol2, cs_sf, ok_pair, 2, 0, 8, p_sf, nullptr, ToolTokens{}, think2, uint16_t(1u << 1)) != STATUS_REJECTED_COMMIT)
            return fail("bad_rows_mask sentinel on accepted row 1 was not rejected");
        if (commit_barrier(pol2, cs_sf, ok_pair, 1, 0, 8, p_sf, nullptr, ToolTokens{}, think2, uint16_t(1u << 2)) != STATUS_OK)
            return fail("discarded suffix sentinel on row 2 falsely rejected valid row 0");

        // get_normal_byte_bits_u32 MUST clear EOS(4) & control(5..8, 12) and set NORMAL/BYTE(0..3, 9..11, 13..14)
        auto nb = get_normal_byte_bits_u32(pol2);
        auto nb_bit = [&](uint32_t t) { return ((*nb)[t >> 5] >> (t & 31u)) & 1u; };
        if (nb_bit(4) != 0u || nb_bit(5) != 0u || nb_bit(6) != 0u || nb_bit(7) != 0u || nb_bit(8) != 0u || nb_bit(12) != 0u)
            return fail("normal_byte_bits included EOS or control tokens");
        if (nb_bit(0) != 1u || nb_bit(1) != 1u || nb_bit(2) != 1u || nb_bit(9) != 1u || nb_bit(14) != 1u)
            return fail("normal_byte_bits missed NORMAL or BYTE tokens");
    }

    std::printf("PASS: cpp_strata_barrier_harness (VIS + CH_TOOL passthrough/protected + simplified CHAN_THINK + forward turn channel + strict extra_allow + MTHR saturation)\n");
    return 0;
}
