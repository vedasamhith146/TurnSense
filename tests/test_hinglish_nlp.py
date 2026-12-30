"""Unit tests for Hinglish & English turn-completion linguistic analyzer."""

from __future__ import annotations

from turnsense.nlp.hinglish_analyzer import (
    LINGUISTIC_FEATURE_NAMES,
    extract_linguistic_features,
)


def test_hinglish_dangling_postposition_detected():
    fv = extract_linguistic_features("Mujhe Delhi se...")
    assert fv.values.shape == (len(LINGUISTIC_FEATURE_NAMES),)
    assert fv.as_dict["ends_with_hinglish_dangling"] == 1.0
    assert fv.as_dict["ends_with_ellipsis_or_comma"] == 1.0
    assert fv.as_dict["hinglish_ratio"] > 0.5
    assert fv.as_dict["syntactic_completeness_score"] < 0.30


def test_hinglish_complete_sov_statement_detected():
    fv = extract_linguistic_features("Mujhe Delhi se Mumbai ki kal subah ki flight book karni hai.")
    assert fv.as_dict["ends_with_hindi_terminal_verb"] == 1.0
    assert fv.as_dict["ends_with_any_dangling"] == 0.0
    assert fv.as_dict["syntactic_completeness_score"] > 0.75


def test_hold_phrase_and_english_dangling():
    fv = extract_linguistic_features("Hold on one second, let me check my order number")
    assert fv.as_dict["has_hold_phrase"] == 1.0
    assert fv.as_dict["ends_with_number_or_incomplete_slot"] == 1.0
    assert fv.as_dict["syntactic_completeness_score"] < 0.25


def test_short_confirmation_and_empty_transcript():
    conf = extract_linguistic_features("Haan theek hai")
    assert conf.as_dict["is_short_confirmation"] == 1.0
    assert conf.as_dict["syntactic_completeness_score"] > 0.75

    empty = extract_linguistic_features("")
    assert empty.as_dict["has_transcript"] == 0.0
    assert empty.as_dict["estimated_continuation_prior"] == 0.5
