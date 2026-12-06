"""Unit regression tests derived from real Qwen4-35B-A3B community leak reports (2026-11-16 ~ 2026-12-07)."""
from __future__ import annotations
import pytest

from qwen4_lang_policy import (
    VisibleStreamGuard,
    VisibleStreamViolation,
    reference_allowed_bytes,
    resolve_language_plan,
)


def test_community_hf83_german_han_and_cyrillic_leaks_blocked():
    """HF Qwen4 #83 & #45: German prose leaks Han ('相关信息', '允许') and Russian Cyrillic ('соответende')."""
    plan = resolve_language_plan(
        {},
        [{"role": "user", "content": "Erkläre ausführlich auf Deutsch die Grundsätze der statistischen Aufbewahrung."}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan.profile == "de"
    assert reference_allowed_bytes("Die einzige relevante Information zur Aufbewahrung.".encode(), "de")
    for leaked in (
        "Die einzige相关信息 dazu findet sich",
        "Grundsatz允许 Aufbewahrung",
        "Die соответende Regelung gilt",
    ):
        assert not reference_allowed_bytes(leaked.encode(), "de")
        with pytest.raises(VisibleStreamViolation):
            g = VisibleStreamGuard("de")
            g.feed(leaked)
            g.finish()


def test_community_hf82_polish_han_and_cyrillic_leaks_blocked():
    """HF Qwen4 #82: Polish prose leaks Han ('模型', '训练') and Russian suffix ('bazodanство')."""
    plan = resolve_language_plan(
        {},
        [{"role": "user", "content": "Wyjaśnij szczegółowo po polsku, jak działa platforma programowania i trening dużych modeli."}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan.profile == "pl"
    assert reference_allowed_bytes("Zarządzanie bazami danych i trening dużych modeli językowych.".encode(), "pl")
    for leaked in (
        "platforma i模型 programowania",
        "praktycznie cały训练 dużych modeli",
        "systemy bazodanство w chmurze",
    ):
        assert not reference_allowed_bytes(leaked.encode(), "pl")


def test_community_hf45_japanese_hangul_and_cyrillic_leaks_blocked():
    """HF Qwen4 #45 & keitokei1994: Japanese answers leak Hangul (10.58%) and Cyrillic."""
    plan = resolve_language_plan(
        {},
        [{"role": "user", "content": "東京の四季の移り変わりについて日本語で説明してください。"}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan.profile == "ja"
    assert reference_allowed_bytes("東京の四季は春・夏・秋・冬で移り変わります。".encode(), "ja")
    assert not reference_allowed_bytes("東京の四季は本当に 아름다운 季節です。".encode(), "ja")
    assert not reference_allowed_bytes("東京の四季はсоответ魅力があります。".encode(), "ja")


def test_community_russian_strict_blocks_han_hangul_and_english_intrusions():
    """Russian strict script blocks Han, Hangul, AND stray Latin/English words."""
    assert reference_allowed_bytes("Дождь образуется из мелких капель воды в облаках.".encode(), "ru-strict-script")
    for leaked in (
        "Дождь образуется из tiny капель воды.",
        "Погода и 累计 осадки зимой.",
        "Зимой погода 맑음 и холодно.",
    ):
        assert not reference_allowed_bytes(leaked.encode(), "ru-strict-script")
