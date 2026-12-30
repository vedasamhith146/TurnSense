"""Hinglish (Hindi-English code-switched) & English turn-completion analyzer.

Extracts 22 syntactic, pragmatic, and discourse features specifically engineered
for Indian conversational AI (Hinglish SOV + English SVO code-switching):
- Dangling Hindi postpositions & conjunctions ("se", "ko", "mein", "aur", "toh", "ki")
- Dangling English prepositions, determiners, conjunctions, and auxiliaries
- Trailing & internal hesitation fillers ("umm", "matlab", "arre", "ek second", "ruko")
- SOV Hindi/Hinglish terminal verb/auxiliary completion ("hai", "chahiye", "kar do", "batao")
- Interrogative / imperative markers ("kya", "kab", "kaise", "can you", "?")
- Code-switching ratio, token count, ellipsis/punctuation cues, and semantic completeness
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import numpy as np

LINGUISTIC_FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "char_count",
    "avg_word_len",
    "has_transcript",
    "hinglish_ratio",
    "ends_with_hinglish_dangling",
    "ends_with_english_dangling",
    "ends_with_any_dangling",
    "ends_with_filler",
    "filler_count",
    "has_hold_phrase",
    "ends_with_hindi_terminal_verb",
    "ends_with_english_complete_cue",
    "has_question_marker",
    "ends_with_question_mark",
    "ends_with_period_or_excl",
    "ends_with_ellipsis_or_comma",
    "is_short_confirmation",
    "has_clause_conjunction_near_end",
    "ends_with_number_or_incomplete_slot",
    "syntactic_completeness_score",
    "estimated_continuation_prior",
)

# Hinglish / Romanized Hindi + Devanagari vocabulary for code-switch detection
HINGLISH_VOCAB: frozenset[str] = frozenset({
    "mujhe", "mera", "meri", "mere", "hum", "aap", "tum", "kya", "kab", "kahan",
    "kaise", "kyun", "kitna", "kitne", "kaun", "hai", "hain", "tha", "thi", "the",
    "hoga", "hogi", "karna", "karni", "karne", "karo", "kijiye", "kar", "do", "de",
    "batao", "bata", "bhejo", "chahiye", "nahi", "haan", "han", "theek", "thik",
    "achha", "accha", "arre", "yaar", "matlab", "toh", "aur", "lekin", "kyunki",
    "agar", "jab", "phir", "fir", "bhi", "tak", "baad", "pehle", "se", "ko",
    "mein", "me", "pe", "par", "ka", "ki", "ke", "liye", "wala", "wali", "wale",
    "ek", "do", "teen", "kal", "aaj", "abhi", "subah", "shaam", "raat", "baje",
    "ruko", "dekho", "suno", "socho", "samjha", "mila", "gaya", "gayi", "aayega",
    "aayegi", "dena", "lena", "jana", "aana", "raha", "rahi", "rahe", "sakta",
    "sakti", "paunga", "dijiye", "shukriya", "dhanyavaad", "bhai", "boss", "ji",
    # Devanagari equivalents
    "मुझे", "मेरा", "मेरी", "क्या", "कब", "कहां", "कैसे", "क्यों", "है", "हैं",
    "था", "थी", "करना", "करनी", "करो", "कीजिए", "दो", "चाहिए", "नहीं", "हां",
    "ठीक", "अरे", "मतलब", "तो", "और", "लेकिन", "क्योंकि", "अगर", "से", "को",
    "में", "पर", "का", "की", "के", "लिए", "कल", "आज", "अभी", "रुको", "शुक्रिया",
})

# Dangling Hindi/Hinglish + Devanagari tokens that strongly indicate speaker has NOT finished
HINGLISH_DANGLING_TOKENS: frozenset[str] = frozenset({
    "se", "ko", "mein", "me", "pe", "par", "ka", "ki", "ke", "liye",
    "aur", "ya", "lekin", "magar", "kyunki", "agar", "jab", "toh", "to",
    "matlab", "jaise", "phir", "fir", "tak", "baad", "pehle", "wala", "wali",
    "wale", "ek", "woh", "wo", "yeh", "ye", "is", "us", "kuch", "sab",
    "mera", "meri", "mere", "mujhe", "hum", "aap", "apna", "apni",
    # Devanagari dangling postpositions & conjunctions
    "से", "को", "में", "पर", "का", "की", "के", "लिए", "और", "या", "लेकिन",
    "क्योंकि", "अगर", "जब", "तो", "मतलब", "जैसे", "फिर", "तक", "बाद", "पहले",
})

# Dangling English tokens at utterance end
ENGLISH_DANGLING_TOKENS: frozenset[str] = frozenset({
    "to", "from", "for", "with", "about", "in", "on", "at", "by", "of",
    "and", "or", "but", "because", "if", "when", "while", "that", "which",
    "who", "where", "the", "a", "an", "my", "your", "our", "their", "this",
    "these", "those", "is", "are", "was", "were", "am", "be", "been",
    "will", "would", "can", "could", "should", "shall", "may", "might",
    "have", "has", "had", "do", "does", "did", "want", "need", "going",
    "trying", "looking", "thinking", "actually", "basically", "like", "so",
})

# Fillers & hesitation markers (Hinglish + English + Devanagari)
FILLER_TOKENS: frozenset[str] = frozenset({
    "umm", "um", "uh", "uhh", "uhm", "hmm", "hm", "err", "er", "ah", "ahh",
    "matlab", "arre", "yaar", "actually", "basically", "like",
    "उम्म", "हम्म", "अरे", "मतलब", "यार",
})

HOLD_PHRASES: tuple[str, ...] = (
    "ek second", "ek minute", "one second", "one minute", "wait a sec",
    "hold on", "let me check", "let me think", "let me see", "ruko",
    "ruk jao", "sochne do", "haan toh", "han toh", "bolne toh do",
    "just a second", "give me a second", "ek min", "just a moment",
    "एक सेकंड", "एक मिनट", "रुको", "रुक जाओ", "सोचने दो", "बोलने तो दो",
)

# Hinglish SOV terminal verbs / auxiliaries / closing particles (Romanized + Devanagari)
HINDI_TERMINAL_VERBS: tuple[str, ...] = (
    "hai", "hain", "tha", "thi", "the", "hoga", "hogi", "honge",
    "chahiye", "batao", "bata do", "bhejo", "bhej do", "kar do", "kardo",
    "de do", "dedo", "kijiye", "dijiye", "karo", "dena", "lena",
    "aayega", "aayegi", "mil jayega", "ho gaya", "ho gayi", "gaya", "gayi",
    "sakta", "sakti", "sakte", "paunga", "paungi", "shukriya", "dhanyavaad",
    "theek hai", "thik hai", "chalta hai", "chalega", "bas", "ji",
    "है", "हैं", "था", "थी", "होगा", "होगी", "चाहिए", "बताओ", "भेजो",
    "कर दो", "दे दो", "कीजिए", "दीजिए", "करो", "आएगा", "शुक्रिया", "धन्यवाद", "ठीक है",
)

ENGLISH_COMPLETE_CUES: tuple[str, ...] = (
    "please", "thanks", "thank you", "done", "confirmed", "confirm",
    "correct", "exactly", "sure", "okay", "ok", "yes", "no", "nope",
    "right now", "today", "tomorrow", "asap", "immediately",
)

SHORT_CONFIRMATIONS: frozenset[str] = frozenset({
    "haan", "han", "nahi", "yes", "no", "okay", "ok", "done", "sure",
    "theek hai", "thik hai", "haan theek hai", "yes please", "no thanks",
    "ok done", "haan ji", "ji haan", "bilkul", "sahi hai", "perfect",
    "great", "thanks", "thank you", "shukriya",
    "हां", "नहीं", "ठीक है", "हां ठीक है", "जी हां", "बिल्कुल", "शुक्रिया",
})

QUESTION_STARTERS: frozenset[str] = frozenset({
    "kya", "kab", "kahan", "kaise", "kitna", "kitne", "kyun", "kaun",
    "what", "when", "where", "why", "how", "who", "which", "whose",
    "can", "could", "will", "would", "do", "does", "did", "is", "are",
    "क्या", "कब", "कहां", "कैसे", "कितना", "क्यों", "कौन",
})

CONJUNCTIONS: frozenset[str] = frozenset({
    "aur", "lekin", "par", "kyunki", "agar", "toh", "ya",
    "and", "but", "because", "if", "or", "so", "though", "although",
    "और", "लेकिन", "पर", "क्योंकि", "अगर", "तो", "या",
})

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F']+")


@dataclass
class LinguisticFeatureVector:
    values: np.ndarray  # shape (22,), float32
    as_dict: dict[str, float]
    cues: list[str]


def extract_linguistic_features(transcript: str) -> LinguisticFeatureVector:
    """Extract 22 Hinglish & English turn-completion features from partial/full text."""
    raw = (transcript or "").strip()
    lower = raw.lower()
    tokens = _TOKEN_RE.findall(lower)
    n_words = len(tokens)
    n_chars = len(raw)
    has_transcript = 1.0 if n_words > 0 else 0.0

    cues: list[str] = []

    if n_words == 0:
        vals = np.zeros(len(LINGUISTIC_FEATURE_NAMES), dtype=np.float32)
        vals[21] = 0.5  # neutral continuation prior when no transcript yet
        return LinguisticFeatureVector(
            values=vals,
            as_dict={k: float(v) for k, v in zip(LINGUISTIC_FEATURE_NAMES, vals)},
            cues=["no_transcript"],
        )

    avg_word_len = float(np.mean([len(t) for t in tokens]))

    # Hinglish code-switch ratio (Romanized Hindi tokens or Devanagari chars)
    hinglish_hits = sum(
        1 for t in tokens if (t in HINGLISH_VOCAB or any("\u0900" <= ch <= "\u097F" for ch in t))
    )
    hinglish_ratio = float(hinglish_hits / n_words)

    last_tok = tokens[-1]
    last_two = " ".join(tokens[-2:]) if n_words >= 2 else last_tok
    last_three = " ".join(tokens[-3:]) if n_words >= 3 else last_two

    ends_hinglish_dangling = 1.0 if (
        last_tok in HINGLISH_DANGLING_TOKENS or last_two in {"ke liye", "ke baad", "ke pehle", "haan toh", "han toh"}
    ) else 0.0
    ends_english_dangling = 1.0 if (
        last_tok in ENGLISH_DANGLING_TOKENS or last_two in {"want to", "need to", "going to", "trying to", "have to"}
    ) else 0.0
    ends_any_dangling = 1.0 if (ends_hinglish_dangling > 0 or ends_english_dangling > 0) else 0.0

    if ends_hinglish_dangling:
        cues.append(f"dangling_hinglish('{last_tok}')")
    elif ends_english_dangling:
        cues.append(f"dangling_english('{last_tok}')")

    ends_filler = 1.0 if last_tok in FILLER_TOKENS else 0.0
    filler_count = float(sum(1 for t in tokens if t in FILLER_TOKENS))
    if ends_filler:
        cues.append(f"trailing_filler('{last_tok}')")

    has_hold_phrase = 1.0 if any(p in lower for p in HOLD_PHRASES) else 0.0
    if has_hold_phrase:
        cues.append("hold_phrase")

    ends_hindi_verb = 1.0 if (
        any(last_two == v or last_tok == v or last_three.endswith(v) for v in HINDI_TERMINAL_VERBS)
        and not ends_hinglish_dangling
    ) else 0.0
    if ends_hindi_verb:
        cues.append(f"hindi_terminal_verb('{last_two}')")

    ends_english_cue = 1.0 if any(last_two == v or last_tok == v for v in ENGLISH_COMPLETE_CUES) else 0.0
    if ends_english_cue:
        cues.append(f"english_closing_cue('{last_tok}')")

    ends_qmark = 1.0 if raw.endswith("?") else 0.0
    ends_period_excl = 1.0 if (raw.endswith(".") and not raw.endswith("...")) or raw.endswith("!") else 0.0
    ends_ellipsis_comma = 1.0 if (raw.endswith("...") or raw.endswith(",") or raw.endswith("-") or raw.endswith("—")) else 0.0

    has_question = 1.0 if (
        ends_qmark > 0
        or tokens[0] in QUESTION_STARTERS
        or any(t in {"kya", "kab", "kahan", "kaise", "kitna", "kitne", "kyun"} for t in tokens)
    ) else 0.0
    if has_question and not ends_any_dangling:
        cues.append("question_intent")

    cleaned_phrase = " ".join(tokens)
    is_short_confirm = 1.0 if cleaned_phrase in SHORT_CONFIRMATIONS else 0.0
    if is_short_confirm:
        cues.append("short_confirmation")

    # Conjunction within last 2 tokens -> likely mid-clause continuation
    tail_window = tokens[-2:]
    has_conj_near_end = 1.0 if any(t in CONJUNCTIONS for t in tail_window) else 0.0

    # Ends with bare number / currency / slot prefix ("rupees", "order", "flight", "number")
    slot_prefixes = {"order", "number", "flight", "train", "rs", "rupees", "date", "time", "address", "pin"}
    ends_incomplete_slot = 1.0 if last_tok in slot_prefixes else 0.0
    if ends_incomplete_slot:
        cues.append(f"open_slot('{last_tok}')")

    # Composite syntactic completeness heuristic in [0, 1]
    score = 0.48
    if n_words >= 4:
        score += 0.10
    if ends_hindi_verb:
        score += 0.28
    if ends_english_cue:
        score += 0.20
    if is_short_confirm:
        score += 0.36
    if ends_qmark:
        score += 0.26
    if ends_period_excl:
        score += 0.16
    if has_question and n_words >= 3 and not ends_any_dangling:
        score += 0.14
    if ends_any_dangling:
        score -= 0.42
    if ends_filler:
        score -= 0.36
    if has_hold_phrase:
        score -= 0.44
    if ends_ellipsis_comma:
        score -= 0.30
    if has_conj_near_end:
        score -= 0.20
    if ends_incomplete_slot:
        score -= 0.28
    if n_words <= 2 and not is_short_confirm:
        score -= 0.16

    syntactic_completeness = float(np.clip(score, 0.02, 0.98))
    continuation_prior = float(1.0 - syntactic_completeness)

    vals = np.array(
        [
            float(n_words),
            float(n_chars),
            avg_word_len,
            has_transcript,
            hinglish_ratio,
            ends_hinglish_dangling,
            ends_english_dangling,
            ends_any_dangling,
            ends_filler,
            filler_count,
            has_hold_phrase,
            ends_hindi_verb,
            ends_english_cue,
            has_question,
            ends_qmark,
            ends_period_excl,
            ends_ellipsis_comma,
            is_short_confirm,
            has_conj_near_end,
            ends_incomplete_slot,
            syntactic_completeness,
            continuation_prior,
        ],
        dtype=np.float32,
    )
    return LinguisticFeatureVector(
        values=vals,
        as_dict={k: round(float(v), 4) for k, v in zip(LINGUISTIC_FEATURE_NAMES, vals)},
        cues=cues,
    )
