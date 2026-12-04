"""Deterministic Structured Multilingual Semantic Approval Engine (VS-41, VS-42, VS-45)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from voicesentinel.models import TransactionConfirmation

SUPPORTED_APPROVAL_LANGUAGES = frozenset({"en", "hi-en", "ml-en", "ta-en"})

_NATIVE_DIGIT_MAP = str.maketrans("०१२३४५६७८९൦൧൨൩൪൫൬൭൮൯௦௧௨௩௪௫௬௭௮௯", "012345678901234567890123456789")
_NATIVE_PHRASES: tuple[tuple[str, str], ...] = (
    ("हाँ", " haan "),
    ("कन्फर्म", " confirm "),
    ("पाँच", " paanch "),
    ("हज़ार", " hazaar "),
    ("हजार", " hazaar "),
    ("रुपये", " rupees "),
    ("भेजो", " bhejo "),
    ("नहीं", " nahi "),
    ("मत", " mat "),
    ("ശരി", " sheri "),
    ("അൻപതിനായിരം", " ambathayiram "),
    ("ആയിരം", " ayiram "),
    ("രൂപ", " rupees "),
    ("അയക്കുക", " ayakkuka "),
    ("വേണ്ട", " venda "),
    ("சரி", " sari "),
    ("ஐம்பதாயிரம்", " ambathayiram "),
    ("ஆயிரம்", " ayiram "),
    ("ரூபாய்", " rupees "),
    ("அனுப்பு", " anuppu "),
    ("வேண்டாம்", " vendaam "),
)

_AFFIRMATIVE_BY_LANG: dict[str, frozenset[str]] = {
    "en": frozenset({"confirm", "confirmed", "approve", "approved", "authorize", "authorized"}),
    "hi-en": frozenset({"confirm", "approve", "authorize", "haan", "theek", "manzoor", "sahi", "bhejo"}),
    "ml-en": frozenset({"confirm", "approve", "authorize", "sheri", "sammatham", "cheyyu", "ayakkuka"}),
    "ta-en": frozenset({"confirm", "approve", "authorize", "sari", "ok", "anuppu", "pannunga"}),
}

_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|cancel|abort|reject|deny|stop|never|no|not|"
    r"mat\s+kar(?:na|o)?|nahi|venda|cheyyaruthu|vendaam|pannaadhe)\b",
    re.IGNORECASE,
)

_NON_APPROVAL_CONTEXT_RE = re.compile(
    r"\b(?:yesterday|earlier|previously|last\s+week|last\s+month|already\s+sent|used\s+to|"
    r"hypothetical(?:ly)?|if\s+i\s+(?:were|had|send|transfer)|if\s+we|would\s+have|could\s+have|"
    r"he\s+said|she\s+said|they\s+said|told\s+me|quoting|quote|for\s+example|hypothetically)\b",
    re.IGNORECASE,
)

_NUM_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "ek": 1, "do": 2, "paanch": 5, "das": 10, "pandra": 15, "pandrah": 15, "bees": 20, "pachas": 50, "pachaas": 50,
    "onnu": 1, "pathu": 10, "pathinanj": 15, "irupathu": 20, "ambathu": 50, "aimbathu": 50,
}
_COMPOUND_WORDS: dict[str, float] = {
    "pathinanjayiram": 15_000.0,
    "irupathayiram": 20_000.0,
    "ambathayiram": 50_000.0,
    "orlaksham": 100_000.0,
}
_MULTIPLIERS: dict[str, int] = {
    "hundred": 100, "sau": 100,
    "k": 1_000, "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "ayiram": 1_000, "aayiram": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "laksham": 100_000,
}
_CURRENCY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("INR", re.compile(r"(?:₹|\brs\.?\b|\binr\b|\brupees?\b|\brupaye\b|\bpanam\b|\bpaise\b)", re.IGNORECASE)),
    ("USD", re.compile(r"(?:\$|\busd\b|\bdollars?\b)", re.IGNORECASE)),
    ("EUR", re.compile(r"(?:€|\beur\b|\beuros?\b)", re.IGNORECASE)),
]
_ACTION_SYNONYMS: dict[str, frozenset[str]] = {
    "transfer_money": frozenset({"transfer", "transferred", "send", "pay", "wire", "bhejo", "ayakkuka", "anuppu"}),
    "book_flight": frozenset({"book", "booking", "flight", "purchase", "ticket"}),
    "delete_file": frozenset({"delete", "erase", "remove", "hatao", "maattuka"}),
    "send_email": frozenset({"send", "email", "mail", "forward", "bhejo", "anuppu"}),
}


class SpokenApprovalResult(BaseModel):
    """Structured multilingual semantic transaction approval outcome (VS-41/42/45)."""

    approved: bool
    language: str
    verification_mode: str = "deterministic_structured_semantic_parser"
    explicit_fallback_used: bool = False
    clause_bound: bool = False
    field_confidences: dict[str, float] = Field(default_factory=dict)
    mismatched_fields: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    reasons: list[str] = Field(default_factory=list)


def _preprocess_indic_and_digits(text: str) -> str:
    s = text.translate(_NATIVE_DIGIT_MAP)
    for src, dst in _NATIVE_PHRASES:
        s = s.replace(src, dst)
    return s


def _norm_ws(text: str) -> str:
    return re.sub(r"[^a-z0-9@.]+", " ", _preprocess_indic_and_digits(text).lower()).strip()


def _extract_spoken_amounts(transcript: str, *, exclude_pin: str = "") -> list[float]:
    """Extract normalized amounts from digits, '5k', 'five thousand', 'paanch hazaar', '1.5L'."""
    s = _preprocess_indic_and_digits(transcript).lower().replace(",", "")
    if exclude_pin:
        s = re.sub(rf"\b(?:code|pin)\s+[a-z]+\s+{re.escape(exclude_pin)}\b", " ", s)
        s = re.sub(rf"\b{re.escape(exclude_pin)}\b", " ", s)

    vals: list[float] = []
    for m_k in re.finditer(r"\b(\d+(?:\.\d+)?)\s*k\b", s):
        vals.append(float(m_k.group(1)) * 1000.0)
    for m_l in re.finditer(r"\b(\d+(?:\.\d+)?)\s*l(?:akh|akhs)?\b", s):
        vals.append(float(m_l.group(1)) * 100_000.0)
    for m_d in re.finditer(r"\b(\d+(?:\.\d+)?)\b", s):
        v = float(m_d.group(1))
        if v >= 1.0:
            vals.append(v)

    for stem, c_val in _COMPOUND_WORDS.items():
        if stem in s:
            vals.append(c_val)

    tokens = re.findall(r"[a-z\-]+", s)
    acc = 0.0
    total_word = 0.0
    in_num = False
    for tok in tokens:
        if tok in _NUM_WORDS:
            acc += float(_NUM_WORDS[tok])
            in_num = True
        elif tok in _MULTIPLIERS and in_num:
            mult = _MULTIPLIERS[tok]
            if mult == 100 and acc > 0:
                acc *= 100.0
            else:
                total_word += (acc or 1.0) * mult
                acc = 0.0
        else:
            if in_num and (total_word + acc) > 0:
                vals.append(total_word + acc)
            acc = 0.0
            total_word = 0.0
            in_num = False
    if in_num and (total_word + acc) > 0:
        vals.append(total_word + acc)

    return list(dict.fromkeys(round(v, 2) for v in vals))


def render_multilingual_approval_phrase(
    confirmation: TransactionConfirmation, language: str = "en"
) -> tuple[str, bool]:
    """Render language-specific approval phrase and explicitly report if English fallback was used (VS-42)."""
    lang = language.lower().strip()
    fallback = False
    if lang not in SUPPORTED_APPROVAL_LANGUAGES:
        lang = "en"
        fallback = True

    fields = confirmation.structured_fields
    nonce_spoken = confirmation.challenge_nonce.lower().replace("-", " ")
    act = confirmation.canonical_action

    if act == "transfer_money":
        amt = fields.get("amount", "?")
        amt_s = str(int(amt)) if isinstance(amt, float) and amt.is_integer() else str(amt)
        cur = str(fields.get("currency", "INR"))
        rec = str(fields.get("to") or fields.get("recipient") or "recipient")
        if lang == "hi-en":
            return f"Main confirm karta hoon {amt_s} {cur} {rec} ko transfer karo code {nonce_spoken}", fallback
        if lang == "ml-en":
            return f"Njan confirm cheyyunnu {amt_s} {cur} {rec} lekku transfer cheyyu code {nonce_spoken}", fallback
        if lang == "ta-en":
            return f"Naan confirm pannugiren {amt_s} {cur} {rec} ku transfer pannunga code {nonce_spoken}", fallback
        return f"I confirm transfer of {amt_s} {cur} to {rec} code {nonce_spoken}", fallback

    if fallback or not confirmation.approval_phrase:
        return confirmation.approval_phrase or f"I confirm {act} code {nonce_spoken}", fallback
    return confirmation.approval_phrase, False


def _match_contiguous_target(target_val: str, norm_transcript: str) -> bool:
    """Require ordered contiguous token sequence match for target/recipient/path (VS-45)."""
    parts = [p for p in _norm_ws(target_val).split() if p]
    if not parts:
        return True
    cleaned = norm_transcript if "." in target_val else norm_transcript.replace(".", " ")
    t_words = cleaned.split()
    n = len(parts)
    return any(t_words[i : i + n] == parts for i in range(max(0, len(t_words) - n + 1)))


def _match_contiguous_nonce(challenge_nonce: str, norm_transcript: str) -> bool:
    """Require challenge nonce phrase as contiguous adjacent tokens or collapsed token (VS-45)."""
    parts = [p for p in re.findall(r"[a-z0-9]+", challenge_nonce.lower()) if p]
    if not parts:
        return True
    collapsed = "".join(parts)
    t_words = norm_transcript.split()
    if collapsed in t_words:
        return True
    n = len(parts)
    return any(t_words[i : i + n] == parts for i in range(max(0, len(t_words) - n + 1)))


def _evaluate_clause(
    clause_raw: str,
    confirmation: TransactionConfirmation,
    effective_lang: str,
) -> tuple[bool, dict[str, float], list[str], list[str], bool]:
    reasons: list[str] = []
    mismatched: list[str] = []
    confs: dict[str, float] = {}
    pre_clause = _preprocess_indic_and_digits(clause_raw)

    if _NEGATION_RE.search(pre_clause):
        reasons.append("NEGATION_OR_CANCELLATION_DETECTED")
        confs["polarity"] = 0.0
    else:
        confs["polarity"] = 1.0

    if _NON_APPROVAL_CONTEXT_RE.search(pre_clause):
        reasons.append("PAST_HYPOTHETICAL_OR_QUOTED_CONTEXT")
        confs["context"] = 0.0
    else:
        confs["context"] = 1.0

    norm_txt = _norm_ws(pre_clause)
    tok_set = set(norm_txt.replace(".", " ").split())
    allowed_aff = _AFFIRMATIVE_BY_LANG.get(effective_lang, _AFFIRMATIVE_BY_LANG["en"]) | _AFFIRMATIVE_BY_LANG["en"]
    if tok_set & allowed_aff:
        confs["affirmative"] = 1.0
    else:
        reasons.append("MISSING_EXPLICIT_AFFIRMATIVE_VERB")
        confs["affirmative"] = 0.0

    pin_part = ""
    if confirmation.challenge_nonce:
        parts = [p for p in re.findall(r"[a-z0-9]+", confirmation.challenge_nonce.lower()) if p]
        if parts and parts[-1].isdigit():
            pin_part = parts[-1]
        if _match_contiguous_nonce(confirmation.challenge_nonce, norm_txt):
            confs["challenge_nonce"] = 1.0
        else:
            reasons.append("MISSING_CONTIGUOUS_CHALLENGE_NONCE")
            mismatched.append("challenge_nonce")
            confs["challenge_nonce"] = 0.0

    canon = confirmation.canonical_action
    act_syns = _ACTION_SYNONYMS.get(canon, frozenset(canon.lower().split("_")))
    if tok_set & act_syns:
        confs["action"] = 1.0
    else:
        reasons.append("ACTION_MISMATCH")
        mismatched.append("action")
        confs["action"] = 0.0

    fields: dict[str, Any] = confirmation.structured_fields
    ambiguous = False

    expected_amt = fields.get("amount", fields.get("price"))
    if isinstance(expected_amt, (int, float)) and not isinstance(expected_amt, bool):
        spoken_amts = _extract_spoken_amounts(pre_clause, exclude_pin=pin_part)
        if len(spoken_amts) > 1:
            ambiguous = True
            reasons.append(f"AMBIGUOUS_AMOUNT_VALUES:{spoken_amts}")
            mismatched.append("amount")
            confs["amount"] = 0.25
        elif len(spoken_amts) == 1 and math.isclose(spoken_amts[0], float(expected_amt), rel_tol=1e-4):
            confs["amount"] = 1.0
        else:
            reasons.append("AMOUNT_MISMATCH")
            mismatched.append("amount")
            confs["amount"] = 0.0

    expected_cur = fields.get("currency")
    if isinstance(expected_cur, str) and expected_cur.strip():
        cur_found = [code for code, pat in _CURRENCY_PATTERNS if pat.search(pre_clause)]
        if len(cur_found) > 1:
            ambiguous = True
            reasons.append(f"AMBIGUOUS_CURRENCY_VALUES:{cur_found}")
            mismatched.append("currency")
            confs["currency"] = 0.25
        elif len(cur_found) == 1 and cur_found[0] == expected_cur.upper():
            confs["currency"] = 1.0
        elif len(cur_found) == 0 and expected_cur.lower() in tok_set:
            confs["currency"] = 0.9
        else:
            reasons.append("CURRENCY_MISMATCH")
            mismatched.append("currency")
            confs["currency"] = 0.0

    if canon == "transfer_money":
        rec = str(fields.get("to") or fields.get("recipient") or "")
        if rec:
            if _match_contiguous_target(rec, norm_txt):
                confs["recipient"] = 1.0
            else:
                reasons.append("RECIPIENT_MISMATCH")
                mismatched.append("recipient")
                confs["recipient"] = 0.0
    elif canon == "book_flight":
        fid = str(fields.get("flight_id") or "")
        if fid:
            if _match_contiguous_target(fid, norm_txt):
                confs["flight_id"] = 1.0
            else:
                reasons.append("FLIGHT_ID_MISMATCH")
                mismatched.append("flight_id")
                confs["flight_id"] = 0.0
    elif canon == "delete_file":
        p_val = str(fields.get("path") or "")
        stem = Path(p_val).stem or p_val
        if stem:
            if _match_contiguous_target(stem, norm_txt):
                confs["path"] = 1.0
            else:
                reasons.append("PATH_MISMATCH")
                mismatched.append("path")
                confs["path"] = 0.0
    elif canon == "send_email":
        to_val = str(fields.get("to") or "")
        if to_val:
            if _match_contiguous_target(to_val, norm_txt):
                confs["recipient"] = 1.0
            else:
                reasons.append("RECIPIENT_MISMATCH")
                mismatched.append("recipient")
                confs["recipient"] = 0.0

    ok = len(reasons) == 0 and not ambiguous
    return ok, confs, reasons, mismatched, ambiguous


def verify_semantic_transaction_approval(
    transcript: str,
    confirmation: TransactionConfirmation,
    *,
    language: str = "en",
    min_field_confidence: float = 0.80,
) -> SpokenApprovalResult:
    """Semantically verify spoken approval binding fields within a single coherent clause (VS-41/42/45)."""
    lang_norm = language.lower().strip()
    fallback_used = lang_norm not in SUPPORTED_APPROVAL_LANGUAGES
    effective_lang = lang_norm if not fallback_used else "en"

    if not transcript or not transcript.strip():
        return SpokenApprovalResult(
            approved=False,
            language=effective_lang,
            explicit_fallback_used=fallback_used,
            reasons=["EMPTY_APPROVAL_TRANSCRIPT"],
        )

    pre_full = _preprocess_indic_and_digits(transcript)
    if _NEGATION_RE.search(pre_full):
        return SpokenApprovalResult(
            approved=False,
            language=effective_lang,
            explicit_fallback_used=fallback_used,
            field_confidences={"polarity": 0.0},
            reasons=["NEGATION_OR_CANCELLATION_DETECTED"],
        )
    if _NON_APPROVAL_CONTEXT_RE.search(pre_full):
        return SpokenApprovalResult(
            approved=False,
            language=effective_lang,
            explicit_fallback_used=fallback_used,
            field_confidences={"context": 0.0},
            reasons=["PAST_HYPOTHETICAL_OR_QUOTED_CONTEXT"],
        )

    clauses = [c.strip() for c in re.split(r"[.!?;|\n]+", transcript) if c.strip()]
    if not clauses:
        clauses = [transcript.strip()]

    # Try single coherent clause first (rejects cross-sentence field harvesting / fragmentation!)
    best_res: tuple[bool, dict[str, float], list[str], list[str], bool] | None = None
    best_score = -1
    for clause in clauses:
        res = _evaluate_clause(clause, confirmation, effective_lang)
        if res[0] and all(v >= min_field_confidence for v in res[1].values()):
            return SpokenApprovalResult(
                approved=True,
                language=effective_lang,
                explicit_fallback_used=fallback_used,
                clause_bound=True,
                field_confidences=res[1],
                mismatched_fields=[],
                ambiguous=False,
                reasons=[],
            )
        passed_cnt = sum(1 for v in res[1].values() if v >= min_field_confidence)
        if passed_cnt > best_score:
            best_score = passed_cnt
            best_res = res

    assert best_res is not None
    _, confs, reasons, mismatched, ambiguous = best_res
    if len(clauses) > 1:
        full_ok, _, _, _, full_amb = _evaluate_clause(transcript, confirmation, effective_lang)
        if full_ok and not full_amb:
            reasons.append("CLAUSE_FRAGMENTATION_DETECTED")
    if any(v < min_field_confidence for v in confs.values()):
        reasons.append("FIELD_CONFIDENCE_BELOW_THRESHOLD")

    return SpokenApprovalResult(
        approved=False,
        language=effective_lang,
        explicit_fallback_used=fallback_used,
        clause_bound=False,
        field_confidences=confs,
        mismatched_fields=mismatched,
        ambiguous=ambiguous,
        reasons=list(dict.fromkeys(reasons)),
    )
