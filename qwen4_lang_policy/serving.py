"""Request intent router, calibrated language-drift detector, and hardened sealed single-retry verifier."""
from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Callable
from .engine import VisibleStreamGuard, VisibleStreamViolation
from .ucd import DEFAULT_UCD_DIR, LANG_TO_PROFILE, PROFILES

VALID_MODES = frozenset(("auto", "strict", "sealed", "off"))
_EXCLUDED_RE = re.compile(r"```.*?```|`[^`\n]+`|https?://\S+|www\.\S+|(?:[A-Za-z]:\\|/(?:home|usr|var|etc|tmp|opt)/)[^\s\"'<>]+", re.S | re.I)
# Agent/harness XML boilerplate tags that often wrap short non-English user prompts in English scaffolding
_HARNESS_TAG_NAMES = (
    "system-reminder", "t3_code_instructions", "environment_context", "tool_result", "tool_response",
    "available_skills", "user_rules", "ADDITIONAL_METADATA", "SYSTEM_MESSAGE", "runtime_info",
    "pull_request_linking", "artifacts", "messaging", "mcp_servers", "subagents", "skills",
)
_HARNESS_BLOCK_RE = re.compile(
    r"<(?P<tag>" + "|".join(_HARNESS_TAG_NAMES) + r")\b[^>]*>.*?</(?P=tag)>",
    re.S | re.I,
)
_USER_REQ_INNER_RE = re.compile(r"<user_request\b[^>]*>(.*?)</user_request>", re.S | re.I)
# Matched quote pairs only (prevents mismatched delimiter over-capture!)
_QUOTED_RE = re.compile(r'"([^"\n]{1,64})"|\'([^\'\n]{1,64})\'|‘([^’\n]{1,64})’|“([^”\n]{1,64})”|「([^」\n]{1,64})」|『([^』\n]{1,64})』')
_PRESERVE_RE = re.compile(r"그대로|원문\s*그대로|보존|유지|변경하지\s*말|원래\s*(?:단어|표현|표기|글자)|인용|keep\s+verbatim|preserve\s+exact|quote\s+(?:the\s+)?original", re.I)
_MULTI_RE = re.compile(r"한영\s*병렬|병렬\s*표|bilingual\s+table|side-by-side\s+translation", re.I)
_SCRIPTS = {k: re.compile(p) for k, p in (
    ("hang", r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7A3]"), ("han", r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0003347F]"),
    ("kana", r"[\u3040-\u30FF]"), ("cyrl", r"[\u0400-\u052F]"), ("latn", r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]"),
)}

_DIRECTIVES: tuple[tuple[str, re.Pattern[str]], ...] = tuple((k, re.compile(p, re.I)) for k, p in (
    ("ko", r"(?:한국어|우리말|한글)(?:로만|만으로|으로만|로|만|으로)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력|말해|정리|응답|표시)|\b(?:answer|respond|reply|write|explain|summarize|output|speak|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Korean\b|\buse\s+Korean\b|\bKorean\s+only\b"),
    ("en", r"(?:영어|영문)(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|summarize|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+English\b"),
    ("de", r"독일어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+German\b|\bauf\s+Deutsch\b"),
    ("fr", r"프랑스어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+French\b|\ben\s+fran[cç]ais\b"),
    ("es", r"스페인어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+Spanish\b|\ben\s+espa[nñ]ol\b"),
    ("vi", r"베트남어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+Vietnamese\b|bằng\s+tiếng\s+Việt"),
    ("ru", r"러시아어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력|번역해)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+Russian\b|на\s+русском"),
    ("uk", r"우크라이나어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+Ukrainian\b|українською"),
    ("pl", r"폴란드어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|summarize|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+Polish\b|\bpo\s+polsku\b"),
    ("sr-Cyrl", r"\b(?:sr-Cyrl|Serbian\s+Cyrillic)\b|세르비아어\s*키릴"),
    ("sr-Latn", r"\b(?:sr-Latn|Serbian\s+Latin)\b|세르비아어\s*라틴"),
    ("ja", r"일본어(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+Japanese\b|日本語で"),
    ("zh-Hans", r"(?:중국어|간체자|간체)(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:in|into)\s+(?:Simplified\s+)?Chinese\b|用(?:简体)?中文"),
    ("zh-Hant", r"(?:번체자|번체|대만어)(?:로|만으로)\s*(?:답|써|쓰|작성|번역|설명|요약|출력)|\b(?:in|into)\s+Traditional\s+Chinese\b|用繁體中文"),
))

# Simplified-only vs Traditional-only high-frequency discriminators
_ZH_SIMP_CHARS = set("简体验语言书写测试为这国学发时实对会来与从进动经关电现机业点问说长开产高关种给义认")
_ZH_TRAD_CHARS = set("簡體言語書寫測試為這國學發時實對會來與從進動經關電現機業點問說長開產高種給義認繁漢")

_WORDS = {k: frozenset(v.split()) for k, v in {
    "en": "the and that this with from for are was were have has not but which would there their about into should however because therefore conclusion summary finally done in of to is it on as by or an at be why how what when where can does do explain describe write sentences",
    "de": "der die das und ist nicht mit eine einen einer einem auf für werden wird auch sich dass oder aber nach über durch kann sind schließlich zusammenfassend",
    "fr": "les des une est que dans pour pas sur avec plus par sont mais comme cette nous vous être fait aussi tout donc enfin cependant",
    "es": "los las una que con por para del como pero más sus sobre este esta también entre desde puede son está porque finalmente embargo",
    "pl": "jest oraz przez dla się nie tak jak lub ale czy też przy przed pod nad bez między podczas ponieważ dlatego również można które który która podsumowanie",
    "vi": "của và là trong cho với không được một các này những người khi đến như nhưng vì nên cuối cùng kết luận",
    "sr-Latn": "je su da za na sa od koji koja koje ili ali kao nije može što tako ovaj ova ovo kroz prema dakle zaključak",
    "ru": "и в не на что с по это как к но из у за от для при или также чтобы если быть может которые однако таким образом итоге",
    "uk": "і в не на що з по це як до але із у за від для при або також щоб якщо бути може які проте отже підсумку",
    "sr-Cyrl": "је су да за на са од који која које или али као није може што тако овај ова ово кроз према дакле закључак",
}.items()}
_UNIQUE = {
    "ru": set("ыэъё"), "uk": set("іїєґ"), "sr-Cyrl": set("ђјљњћџ"),
    "de": set("äöüß"), "fr": set("àâçéèêëîïôùûüœæ"), "es": set("áéíóúñ¿¡"), "pl": set("ąćęłńóśźż"),
    "sr-Latn": set("čćđšž"), "vi": set("ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"),
}
_PROMPTS = {
    "ko": "최종 가시 답변의 모든 자연어 설명·전환·결론을 한국어로 작성하라. 명시된 고유명사·코드·인용만 원문 보존하고 한자·키릴 문자를 섞지 마라.",
    "en": "Write the entire visible final answer in English, including transitions and conclusion.",
    "de": "Schreibe die gesamte sichtbare Antwort einschließlich Schlussfolgerung auf Deutsch.",
    "fr": "Rédige toute la réponse visible en français, y compris la conclusion.",
    "es": "Escribe toda la respuesta visible en español, incluida la conclusión.",
    "pl": "Napisz całą widoczną odpowiedź wyłącznie po polsku, łącznie z podsumowaniem.",
    "vi": "Hãy viết toàn bộ câu trả lời hiển thị bằng tiếng Việt, bao gồm cả phần kết luận.",
    "ru": "Напиши весь видимый ответ целиком на русском языке, включая заключительный абзац.",
    "uk": "Напиши всю видиму відповідь українською мовою до самого кінця.",
    "sr-Cyrl": "Напиши цео видљиви одговор на српском језику ћирилицом.",
    "sr-Latn": "Napiši ceo vidljivi odgovor na srpskom jeziku latinicom.",
    "ja": "最終的な可視回答はすべて自然な日本語で記述してください。",
    "zh-Hans": "请全程使用简体中文撰写最终可见回答。",
    "zh-Hant": "請全程使用繁體中文撰寫最終可見回答。",
}


def _extract_quoted_literals(text: str) -> list[str]:
    out: list[str] = []
    for m in _QUOTED_RE.finditer(text):
        lit = next(g for g in m.groups() if g is not None)
        if lit and lit not in out:
            out.append(lit)
    return out


def _strip_harness_wrappers(text: str) -> str:
    m_inner = _USER_REQ_INNER_RE.findall(text)
    s = "\n".join(m_inner) if m_inner else text
    return _HARNESS_BLOCK_RE.sub(" ", s)


_NEG_BEFORE_RE = re.compile(r"(?:\b(?:don'?t|do\s+not|never|not|avoid|stop)\s*)$", re.I)
_NEG_AFTER_RE = re.compile(r"^(?:\w{0,4}(?:하지\s*말|하지\s*마|말고|말아|금지|안\s*돼|않))", re.I)


def _match_directive(text: str) -> str | None:
    hits: list[tuple[int, str]] = []
    for lg, pat in _DIRECTIVES:
        for m in pat.finditer(text):
            before = text[max(0, m.start() - 20) : m.start()]
            after = text[m.end() : m.end() + 20]
            if _NEG_BEFORE_RE.search(before) or _NEG_AFTER_RE.search(after):
                continue
            hits.append((m.start(), lg))
    if not hits:
        return None
    hits.sort()
    return hits[-1][1]


def _has_korean_prose(text: str) -> bool:
    return len(_SCRIPTS["hang"].findall(text)) >= 3 and len(_SCRIPTS["kana"].findall(text)) == 0


def strip_excluded_spans(text: str, protected_literals: tuple[str, ...] = ()) -> str:
    s = _EXCLUDED_RE.sub(" ", text)
    for lit in sorted(protected_literals, key=len, reverse=True):
        if lit: s = s.replace(lit, " ")
    return s


def _content_text(v: object) -> str | None:
    if isinstance(v, str): return v
    if v is None: return ""
    if isinstance(v, list) and all(isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text") and isinstance(p.get("text"), str) for p in v):
        return "\n".join(p["text"] for p in v)
    return None


def detect_prose_language(text: str, protected_literals: tuple[str, ...] = (), *, min_alpha: int = 12) -> tuple[str | None, float]:
    c = strip_excluded_spans(text, protected_literals)
    cnt = {k: len(rx.findall(c)) for k, rx in _SCRIPTS.items()}
    tot = sum(cnt.values())
    # Hangul is uniquely Korean: even short Korean prompts (e.g. "요약해줘", "누적 설명") unambiguously select ko.
    if cnt["hang"] >= 2 and tot > 0 and cnt["hang"] / tot >= 0.40 and cnt["kana"] == 0 and cnt["han"] == 0:
        return "ko", min(1.0, 0.70 + 0.30 * cnt["hang"] / tot)
    if tot < min_alpha: return None, 0.0
    if cnt["hang"] >= 3 and cnt["hang"] / tot >= 0.30: return "ko", min(1.0, 0.65 + 0.35 * cnt["hang"] / tot)
    if cnt["kana"] >= 2 and (cnt["kana"] + cnt["han"]) / tot >= 0.35: return "ja", min(1.0, 0.70 + 0.30 * (cnt["kana"] + cnt["han"]) / tot)
    if cnt["han"] >= 4 and cnt["han"] / tot >= 0.40 and not cnt["kana"] and not cnt["hang"]:
        simp = sum(ch in _ZH_SIMP_CHARS for ch in c)
        trad = sum(ch in _ZH_TRAD_CHARS for ch in c)
        if trad > simp:
            return "zh-Hant", min(1.0, 0.70 + 0.30 * (trad - simp) / (trad + simp + 1))
        if simp > trad:
            return "zh-Hans", min(1.0, 0.70 + 0.30 * (simp - trad) / (simp + trad + 1))
        return "zh-Hans", 0.65

    low, words = c.lower(), re.findall(r"[^\W\d_]+", c.lower())
    for fam, langs, ratio, w_mul, c_mul, min_s, gap in (
        ("cyrl", ("ru", "uk", "sr-Cyrl"), 0.45, 2.0, 3.0, 2.0, 1.0),
        ("latn", ("en", "de", "fr", "es", "pl", "vi", "sr-Latn"), 0.50, 2.0, 2.5, 4.0, 1.4),
    ):
        if cnt[fam] / tot >= ratio:
            sc = {lg: sum(w in _WORDS[lg] for w in words) * w_mul + sum(low.count(ch) for ch in _UNIQUE.get(lg, ())) * c_mul for lg in langs}
            (best_lg, best_s), (_, runner) = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:2]
            if best_s >= min_s and (best_s > runner if gap == 1.0 else best_s >= runner * gap):
                return best_lg, min(1.0, 0.58 + 0.42 * (best_s - runner) / (best_s + 2.0))
            return None, 0.0
    return None, 0.0


@dataclass(frozen=True)
class RequestPolicyPlan:
    mode: str; profile: str | None; target_language: str | None; preserve_literals: tuple[str, ...]
    directive: str | None; allow_thinking: bool; reason: str; header_value: str


def resolve_language_plan(req: dict, messages: list[dict], *, operator_enabled: bool, engine_certified: bool,
                          header_target: str | None = None, alias_target: str | None = None,
                          user_preferred_lang: str | None = None, require_protected: bool = False) -> RequestPolicyPlan:
    for k in [k for k in req if isinstance(k, str) and k.startswith("_strata_lang_")]: req.pop(k, None)
    for bad in ("adapter_path", "lora_path", "head_mask_path", "utf8_table_path"):
        if bad in req: raise ValueError(f"language_policy: client may not specify {bad}")

    lp = req.get("language_policy")
    if lp is None: mode, body_t, pres = "auto", None, []
    elif isinstance(lp, dict):
        mode, body_t, raw_p = lp.get("mode", "auto"), lp.get("target"), lp.get("preserve", [])
        if not isinstance(mode, str) or mode not in VALID_MODES: raise ValueError("invalid language_policy.mode")
        if body_t is not None and not isinstance(body_t, str): raise ValueError("invalid language_policy.target")
        if not isinstance(raw_p, list) or len(raw_p) > 32 or not all(isinstance(x, str) and 0 < len(x) <= 64 for x in raw_p):
            raise ValueError("invalid language_policy.preserve")
        pres = list(raw_p)
    else: raise ValueError("language_policy must be an object")

    explicit = set()
    for t in (body_t, header_target, alias_target):
        if t is not None:
            if t.lower() not in LANG_TO_PROFILE: raise ValueError(f"unsupported target {t!r}")
            explicit.add(LANG_TO_PROFILE[t.lower()])
    if len(explicit) > 1: raise ValueError(f"conflicting targets {sorted(explicit)}")
    auth = next(iter(explicit), None)

    if mode == "off": return RequestPolicyPlan("off", None, None, (), None, True, "client-off", "off")
    if not operator_enabled:
        if mode in ("strict", "sealed"): raise ValueError("operator disabled protection")
        return RequestPolicyPlan("off", None, None, (), None, True, "operator-off", "off")
    if not engine_certified: raise ValueError("certified protection path unavailable")

    # Reject unsupported structured-output / logprobs / unregistered-tool combinations in strict/sealed BEFORE body emission!
    fmt = req.get("response_format")
    if isinstance(req.get("text"), dict) and req["text"].get("format") is not None: fmt = req["text"]["format"]
    if fmt and (not isinstance(fmt, dict) or fmt.get("type") != "text"):
        if mode in ("strict", "sealed") or require_protected: raise ValueError("structured-output unsupported on protected path")
        return RequestPolicyPlan("off", None, None, (), None, True, "structured-output", "off/structured-output")
    if req.get("logprobs") or req.get("top_logprobs") is not None:
        if mode in ("strict", "sealed") or require_protected: raise ValueError("logprobs unsupported on protected path")
        return RequestPolicyPlan("off", None, None, (), None, True, "logprobs", "off/logprobs")

    # Check ONLY the current user turn for non-text input (do not let old history break plain-text turns)
    user_msgs = [m for m in messages if m.get("role") == "user"]
    cur_text = _content_text(user_msgs[-1].get("content")) if user_msgs else ""
    if cur_text is None:
        if mode in ("strict", "sealed") or require_protected: raise ValueError("non-text input unsupported on protected path")
        return RequestPolicyPlan("off", None, None, (), None, True, "non-text-input", "off/non-text")

    if _MULTI_RE.search(cur_text) and auth is None:
        if mode in ("strict", "sealed") or require_protected:
            raise ValueError("multilingual request requires registered profile")
        return RequestPolicyPlan("off", None, None, (), None, True, "multilingual-request", "off/multilingual")

    cur_unwrapped = _strip_harness_wrappers(cur_text)
    if _PRESERVE_RE.search(cur_unwrapped):
        for lit in _extract_quoted_literals(cur_unwrapped):
            if lit not in pres and len(pres) < 32: pres.append(lit)
    pres_t = tuple(pres)

    target, reason = auth, ("authoritative" if auth else "")
    # Strip harness wrappers & quoted text BEFORE matching directives so English scaffolding or quoted instructions never hijack routing!
    unquoted = _QUOTED_RE.sub(" ", strip_excluded_spans(cur_unwrapped))
    if target is None:
        if (d_hit := _match_directive(unquoted)) is not None:
            target, reason = d_hit, "explicit-directive"

    # Collect recent substantive user turns & system/developer directives for agent/tool-loop continuity
    recent_user_cleaned: list[str] = []
    for um in reversed(user_msgs[:-1][-6:]):
        ut = _content_text(um.get("content"))
        if ut:
            uc = _QUOTED_RE.sub(" ", strip_excluded_spans(_strip_harness_wrappers(ut)))
            if uc.strip():
                recent_user_cleaned.append(uc)

    sys_directive: str | None = None
    for sm in messages:
        if sm.get("role") in ("system", "developer"):
            st = _content_text(sm.get("content"))
            if st:
                sd = _match_directive(_QUOTED_RE.sub(" ", strip_excluded_spans(st)))
                if sd is not None:
                    sys_directive = sd

    if target is None:
        prose_clean = strip_excluded_spans(unquoted, pres_t)
        # Asymmetric safety: Hangul is uniquely Korean, and `ko` allows Hang+Latn (preserving English code/tools),
        # whereas `en` hard-blocks 100% of Hangul on GPU. Never let long English harness/code wrappers drown out Hangul!
        if _has_korean_prose(prose_clean):
            target, reason = "ko", "inferred-user-hangul"
        else:
            det, conf = detect_prose_language(prose_clean, min_alpha=4)
            if det and conf >= 0.55:
                target, reason = det, "inferred-user-prose"
            elif recent_user_cleaned:
                for prev in recent_user_cleaned:
                    if (pd := _match_directive(prev)) is not None:
                        target, reason = pd, "prior-user-directive"
                        break
                    if _has_korean_prose(prev):
                        target, reason = "ko", "prior-user-hangul"
                        break
                    pdet, pconf = detect_prose_language(prev, min_alpha=4)
                    if pdet and pconf >= 0.55:
                        target, reason = pdet, "prior-user-prose"
                        break
            if target is None and sys_directive is not None:
                target, reason = sys_directive, "system-directive"
            elif target is None and user_preferred_lang and user_preferred_lang.lower() in LANG_TO_PROFILE:
                target, reason = LANG_TO_PROFILE[user_preferred_lang.lower()], "user-preference-fallback"

    # Guard against destructive `en` downgrade on multi-turn Korean agent sessions (e.g. English tool-result turn after Korean prompt)
    if auth is None and target == "en" and reason == "inferred-user-prose":
        prior_has_ko = any(_match_directive(p) == "ko" or _has_korean_prose(p) for p in recent_user_cleaned[:2])
        if prior_has_ko or sys_directive == "ko":
            target, reason = "ko", "ko-over-mixed-en-harness"

    if target is None:
        if mode in ("strict", "sealed") or require_protected:
            raise ValueError("unable to determine target language on protected path")
        return RequestPolicyPlan("off", None, None, pres_t, None, True, "ambiguous-language", "off/abstain")

    eff = "sealed" if mode == "sealed" else "strict"
    return RequestPolicyPlan(eff, target, target, pres_t, _PROMPTS.get(target), True, reason, f"{eff};profile={target}")


@dataclass(frozen=True)
class DriftVerdict:
    target_language: str; status: str  # "pass" | "drift" | "insufficient_evidence"
    whole_detected: str | None; whole_confidence: float
    final_paragraph_detected: str | None; final_paragraph_confidence: float
    whole_drift: bool; final_paragraph_drift: bool; clause_drift: bool
    natural_prose_alignment_rate: float; protected_ratio: float; abstain_ratio: float
    repetition_gaming: bool; source_copy_gaming: bool; passed: bool


def _trigram_containment(source: str, candidate: str) -> float:
    s = re.sub(r"\s+", " ", source).strip()
    c = re.sub(r"\s+", " ", candidate).strip()
    if len(s) < 30 or len(c) < 30: return 0.0
    sg = {s[i : i + 3] for i in range(len(s) - 2)}
    cg = {c[i : i + 3] for i in range(len(c) - 2)}
    return len(sg & cg) / max(1, len(sg))


def evaluate_language_drift(text: str, target_language: str, *, protected_literals: tuple[str, ...] = (),
                            source_text: str | None = None, drift_confidence_threshold: float = 0.70) -> DriftVerdict:
    if target_language not in PROFILES: raise ValueError(f"unknown target {target_language!r}")
    norm_target = "ru" if target_language == "ru-strict-script" else target_language
    cleaned = strip_excluded_spans(text, protected_literals)
    prot_ratio = max(0.0, min(1.0, 1.0 - len(cleaned) / max(1, len(text))))

    aligned = abstain = eval_n = 0
    paras: list[tuple[str | None, float, str]] = []
    clause_drift = False
    for p in (x.strip() for x in re.split(r"\n\s*\n", cleaned) if x.strip()):
        an = len(re.findall(r"[^\W\d_]", p))
        if not an: continue
        eval_n += an
        lg, cf = detect_prose_language(p, min_alpha=12)
        paras.append((lg, cf, p))
        if lg is None: abstain += an
        elif lg == norm_target: aligned += an
        # Also detect mid-paragraph sentence/clause switches in long single paragraphs!
        for sent in re.split(r"[.!?。！？]\s+", p):
            slg, scf = detect_prose_language(sent, min_alpha=24)
            if slg and slg != norm_target and scf >= drift_confidence_threshold:
                clause_drift = True

    w_lg, w_cf = detect_prose_language(cleaned, min_alpha=12)
    # Inspect the ACTUAL final natural-language paragraph (do NOT walk backward past a short foreign conclusion!)
    f_lg, f_cf = (paras[-1][0], paras[-1][1]) if paras else (None, 0.0)
    w_drift = bool(w_lg and w_lg != norm_target and w_cf >= drift_confidence_threshold)
    f_drift = bool(f_lg and f_lg != norm_target and f_cf >= drift_confidence_threshold)

    norm_p = [re.sub(r"\s+", " ", p).strip() for _, _, p in paras if len(p) >= 24]
    rep = len(norm_p) >= 3 and len(set(norm_p)) <= len(norm_p) // 2
    copy = bool(source_text and _trigram_containment(source_text, text) >= 0.85)

    align_rate = aligned / eval_n if eval_n else 0.0
    abstain_rate = abstain / eval_n if eval_n else 1.0
    if w_drift or f_drift or clause_drift or rep or copy:
        status, passed = "drift", False
    elif eval_n == 0 or (align_rate == 0.0 and abstain_rate == 1.0):
        status, passed = "insufficient_evidence", False
    else:
        status, passed = "pass", True
    return DriftVerdict(target_language, status, w_lg, w_cf, f_lg, f_cf, w_drift, f_drift, clause_drift,
                        align_rate, prot_ratio, abstain_rate, rep, copy, passed)


class SealedVerificationError(RuntimeError): pass


@dataclass(frozen=True)
class SealedResult:
    text: str; thinking: str; retries_used: int; verdict: DriftVerdict; preserved_ok: bool


def _count_non_overlapping(haystack: str, needle: str) -> int:
    return haystack.count(needle) if needle else 0


def run_sealed_verification(plan: RequestPolicyPlan, generate_fn: Callable[[str | None], str], *,
                            tools_had_side_effects: bool = False, source_text: str | None = None, ucd_dir=DEFAULT_UCD_DIR) -> SealedResult:
    """Hardened sealed verifier: validates AND returns `guard.emitted_visible` (never unvalidated raw input!)."""
    if not plan.profile or not plan.target_language: raise SealedVerificationError("missing resolved language profile")

    def check(cand: str) -> tuple[bool, bool, str, str, DriftVerdict]:
        g = VisibleStreamGuard(plan.profile, allowed_literals=plan.preserve_literals,
                               allow_thinking=plan.allow_thinking, ucd_dir=ucd_dir)
        try:
            g.feed(cand); g.finish(); cok = bool(g.emitted_visible.strip())
        except VisibleStreamViolation:
            cok = False
        # Require independent presence of every registered preservation literal
        rem_vis = g.emitted_visible
        pres_ok = True
        for lit in sorted(plan.preserve_literals, key=len, reverse=True):
            if _count_non_overlapping(rem_vis, lit) < 1:
                pres_ok = False; break
            rem_vis = rem_vis.replace(lit, "\x00", 1)
        v = evaluate_language_drift(g.emitted_visible, plan.target_language,
                                    protected_literals=plan.preserve_literals, source_text=source_text)
        return cok, pres_ok, g.emitted_visible, g.emitted_thinking, v

    c1 = generate_fn(plan.directive)
    cok, pok, vis1, thk1, v = check(c1)
    if cok and pok and v.passed: return SealedResult(vis1, thk1, 0, v, pok)
    if tools_had_side_effects: raise SealedVerificationError("cannot regenerate after side-effecting tool execution")

    c2 = generate_fn((plan.directive or "") + f" [STRICT RETRY: stay strictly in {plan.target_language} through the final paragraph.]")
    cok2, pok2, vis2, thk2, v2 = check(c2)
    if cok2 and pok2 and v2.passed: return SealedResult(vis2, thk2, 1, v2, pok2)
    raise SealedVerificationError(f"sealed failed after 1 retry (char={cok2}, pres={pok2}, status={v2.status})")
