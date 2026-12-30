"""Curated Hinglish & English conversational scenarios with prosodic audio synthesis.

Each scenario represents a realistic voice-AI turn-taking test case (hesitations,
code-switched pauses, complete SOV Hindi statements, questions, short confirmations)
and can be played live in the browser while streaming through TurnSense V2 and
Fixed-Silence baselines side-by-side.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from turnsense.audio.synthesizer import save_wav_pcm16, synthesize_utterance_audio
from turnsense.config import AUDIO_CFG, SCENARIOS_AUDIO_DIR


@dataclass(frozen=True)
class ScenarioSegment:
    transcript: str
    speech_ms: float
    pause_ms: float
    contour: str          # "falling" | "rising" | "flat_hesitation"
    lengthening: bool
    expected_complete: bool
    note: str


@dataclass(frozen=True)
class ConversationalScenario:
    id: str
    title: str
    language: str
    domain: str
    description: str
    base_f0_hz: float
    ai_reply: str
    fixed_interrupt_ghost: str
    segments: tuple[ScenarioSegment, ...]


SCENARIOS: tuple[ConversationalScenario, ...] = (
    ConversationalScenario(
        id="hinglish_delhi_pause",
        title="Hinglish Mid-Clause Pause (\"Mujhe Delhi se...\")",
        language="Hinglish",
        domain="Travel Booking",
        description=(
            "Speaker starts a Hinglish flight request, pauses for 1.6s to think after "
            "the dangling postposition 'se', then completes the sentence. Fixed 500ms/800ms/1200ms "
            "baselines all interrupt prematurely; TurnSense V2 holds and fires right after completion."
        ),
        base_f0_hz=145.0,
        ai_reply="Got it! Searching Delhi → Mumbai flights for tomorrow morning. IndiGo 6E-204 at 7:15 AM is ₹4,850 — shall I book it?",
        fixed_interrupt_ghost="\"Where would you like to travel?\" ← Prematurely cut off user! (User: \"Arre, mujhe bolne toh do!\")",
        segments=(
            ScenarioSegment(
                transcript="Mujhe Delhi se...",
                speech_ms=1100.0,
                pause_ms=1600.0,
                contour="flat_hesitation",
                lengthening=True,
                expected_complete=False,
                note="Dangling Hindi postposition 'se' + flat pitch + vowel lengthening -> HOLD",
            ),
            ScenarioSegment(
                transcript="Mujhe Delhi se Mumbai ki kal subah ki flight book karni hai.",
                speech_ms=1900.0,
                pause_ms=1300.0,
                contour="falling",
                lengthening=False,
                expected_complete=True,
                note="Complete SOV clause ('karni hai') + falling pitch + energy decay -> TRIGGER",
            ),
        ),
    ),
    ConversationalScenario(
        id="voicecart_order_filler",
        title="VoiceCart Ordering with Filler Hesitation",
        language="Hinglish",
        domain="VoiceCart Commerce",
        description=(
            "User orders paneer butter masala and pauses after 'aur umm' while deciding "
            "on a side item. TurnSense detects filler + conjunction and waits without interrupting."
        ),
        base_f0_hz=205.0,
        ai_reply="Added 1× Paneer Butter Masala and 2× Butter Naan to your VoiceCart (₹390). Ready to checkout?",
        fixed_interrupt_ghost="\"Sure, checking out Paneer Butter Masala!\" ← Interrupted before user could add Butter Naan!",
        segments=(
            ScenarioSegment(
                transcript="Bhai ek paneer butter masala add kar do aur umm...",
                speech_ms=1650.0,
                pause_ms=1450.0,
                contour="flat_hesitation",
                lengthening=True,
                expected_complete=False,
                note="Conjunction 'aur' + hesitation filler 'umm' -> HOLD",
            ),
            ScenarioSegment(
                transcript="Bhai ek paneer butter masala add kar do aur do butter naan bhej do.",
                speech_ms=1550.0,
                pause_ms=1250.0,
                contour="falling",
                lengthening=False,
                expected_complete=True,
                note="Complete imperative ('bhej do') + falling contour -> TRIGGER",
            ),
        ),
    ),
    ConversationalScenario(
        id="hinglish_support_question",
        title="Fintech Refund Question (Fast Trigger)",
        language="Hinglish",
        domain="Fintech Support",
        description=(
            "Customer asks a complete Hinglish question with rising interrogative pitch. "
            "TurnSense triggers in ~300ms instead of waiting 1200ms like conservative silence timers."
        ),
        base_f0_hz=152.0,
        ai_reply="Order ST-7812 refund of ₹1,450 was initiated yesterday to your UPI ID and will settle within 24 hours.",
        fixed_interrupt_ghost="No premature interruption, but Fixed 1200ms added ~900ms of awkward dead-air lag.",
        segments=(
            ScenarioSegment(
                transcript="Mera order ST-7812 ka refund abhi tak kyun nahi aaya?",
                speech_ms=1950.0,
                pause_ms=1350.0,
                contour="rising",
                lengthening=False,
                expected_complete=True,
                note="Complete Hinglish question + rising interrogative pitch -> FAST TRIGGER",
            ),
        ),
    ),
    ConversationalScenario(
        id="english_order_cancel_hesitation",
        title="English Support Call — Searching for Order ID",
        language="English",
        domain="Customer Support",
        description=(
            "Caller says 'Hold on one second, let me check my order number' and pauses 1.7s "
            "to read the number. Conventional VAD interrupts immediately; TurnSense waits patiently."
        ),
        base_f0_hz=218.0,
        ai_reply="Order OD-4821 has been cancelled and your full refund has been initiated to your original payment method.",
        fixed_interrupt_ghost="\"Sorry, I didn't catch your order number!\" ← Interrupted while caller was still reading their screen!",
        segments=(
            ScenarioSegment(
                transcript="Hold on one second, let me check my order number",
                speech_ms=1750.0,
                pause_ms=1700.0,
                contour="flat_hesitation",
                lengthening=True,
                expected_complete=False,
                note="Hold phrase + open slot ('number') + flat pitch -> HOLD",
            ),
            ScenarioSegment(
                transcript="It is OD-4821, please cancel it right now.",
                speech_ms=1600.0,
                pause_ms=1250.0,
                contour="falling",
                lengthening=False,
                expected_complete=True,
                note="Complete imperative + closing cue ('right now') -> TRIGGER",
            ),
        ),
    ),
    ConversationalScenario(
        id="hinglish_short_confirm",
        title="Short Hinglish Confirmation (\"Haan theek hai\")",
        language="Hinglish",
        domain="VoiceCart Checkout",
        description=(
            "Short confirmation after AI asks for checkout approval. Adaptive VAD often delays "
            "short utterances unnecessarily; TurnSense recognizes the complete confirmation immediately."
        ),
        base_f0_hz=138.0,
        ai_reply="Order confirmed! Your VoiceCart delivery is scheduled and will arrive in 25 minutes.",
        fixed_interrupt_ghost="Fixed 1200ms waited a full 1.2s after a crisp 2-word confirmation.",
        segments=(
            ScenarioSegment(
                transcript="Haan theek hai, confirm kar do.",
                speech_ms=950.0,
                pause_ms=1250.0,
                contour="falling",
                lengthening=False,
                expected_complete=True,
                note="Short confirmation + terminal verb ('kar do') -> FAST TRIGGER",
            ),
        ),
    ),
    ConversationalScenario(
        id="english_reschedule_question",
        title="English Delivery Reschedule Question",
        language="English",
        domain="Logistics",
        description=(
            "Clean English interrogative request with rising terminal F0 contour."
        ),
        base_f0_hz=195.0,
        ai_reply="Done! Your delivery has been rescheduled to tomorrow evening between 5 PM and 7 PM.",
        fixed_interrupt_ghost="Fixed 1200ms added ~900ms of unnecessary dead-air lag after a clear rising-pitch question.",
        segments=(
            ScenarioSegment(
                transcript="Can you reschedule my delivery to tomorrow evening?",
                speech_ms=1700.0,
                pause_ms=1300.0,
                contour="rising",
                lengthening=False,
                expected_complete=True,
                note="Complete English question + rising F0 -> FAST TRIGGER",
            ),
        ),
    ),
)

SCENARIO_MAP: dict[str, ConversationalScenario] = {s.id: s for s in SCENARIOS}


def build_scenario_audio(scenario: ConversationalScenario) -> tuple[np.ndarray, list[dict]]:
    """Synthesize full multi-segment waveform and frame-level transcript schedule."""
    chunks: list[np.ndarray] = []
    schedule: list[dict] = []
    cursor_ms = 0.0

    for idx, seg in enumerate(scenario.segments):
        wav = synthesize_utterance_audio(
            speech_duration_ms=seg.speech_ms,
            silence_duration_ms=seg.pause_ms,
            contour=seg.contour,
            base_f0_hz=scenario.base_f0_hz,
            terminal_lengthening=seg.lengthening,
            seed=100 + idx * 17 + len(scenario.id),
        )
        chunks.append(wav)
        seg_start = cursor_ms
        seg_end = cursor_ms + seg.speech_ms + seg.pause_ms
        schedule.append({
            "segment_index": idx,
            "start_ms": round(seg_start, 1),
            "speech_end_ms": round(seg_start + seg.speech_ms, 1),
            "end_ms": round(seg_end, 1),
            "transcript": seg.transcript,
            "expected_complete": seg.expected_complete,
            "note": seg.note,
        })
        cursor_ms = seg_end

    full_audio = np.concatenate(chunks).astype(np.float32)
    return full_audio, schedule


def ensure_scenario_wavs() -> dict[str, Path]:
    """Pre-generate playable WAV files for all curated scenarios."""
    SCENARIOS_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for sc in SCENARIOS:
        wav_path = SCENARIOS_AUDIO_DIR / f"{sc.id}.wav"
        if not wav_path.exists():
            audio, _ = build_scenario_audio(sc)
            save_wav_pcm16(wav_path, audio, sample_rate=AUDIO_CFG.sample_rate)
        paths[sc.id] = wav_path
    return paths
