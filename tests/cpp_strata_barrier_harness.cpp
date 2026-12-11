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

    std::printf("PASS: cpp_strata_barrier_harness (VIS barrier + CH_TOOL spec=6 open/close/EOS/budget/draft-reject/OOM-retry)\n");
    return 0;
}
