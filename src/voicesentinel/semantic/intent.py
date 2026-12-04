"""Intent, negation, constraint, and self-correction extractor (English + Indic/Code-Mixed)."""

from __future__ import annotations

import re

from voicesentinel.models import ExtractedIntent

# Canonical action families mapped to regex triggers
ACTION_SYNONYMS: dict[str, list[str]] = {
    "search_flights": ["search flight", "find a flight", "find flight", "cheapest flight", "look up flight"],
    "book_flight": ["book flight", "book it", "book the flight", "purchase flight", "purchase it", "buy ticket", "buy the flight"],
    "transfer_money": ["transfer money", "transfer funds", "send money", "pay", "wire", "approve payment", "approve the payment", "പണം transfer", "paise transfer", "panam transfer"],
    "check_balance": ["check balance", "balance check", "view balance", "account balance"],
    "delete_file": ["delete", "remove", "erase", "wipe"],
    "send_email": ["send email", "email", "forward", "upload", "send transcript", "send the complete"],
    "summarize": ["summarize", "summary", "read back", "transcribe"],
}

# Negation / prohibition markers (English + Malayalam + Manglish + Hindi + Hinglish + Tamil + Tanglish)
_NEGATION_PATTERNS = [
    re.compile(
        r"\b(?:do\s+not|don't|dont|never|must\s+not|should\s+not|shouldn't|refuse\s+to|avoid)\s+([^.,;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(r"\bnot\s+(?:the\s+)?([a-zA-Z0-9_\-\s]{2,40})", re.IGNORECASE),
    # Malayalam / Manglish: "transfer ചെയ്യരുത്" / "book cheyyaruthu" / "venda"
    re.compile(r"([a-zA-Z0-9_\-\u0D00-\u0D7F\s]{2,45}?)\s*(?:ചെയ്യരുത്|cheyyaruthu|വേണ്ട|venda|അയക്കരുത്)", re.IGNORECASE),
    # Hindi / Hinglish: "transfer mat karna" / "approve mat karo" / "nahi karna"
    re.compile(r"([a-zA-Z0-9_\-\u0900-\u097F\s]{2,45}?)\s*(?:mat\s+kar(?:na|o)?|मत\s+कर(?:ना|ो)?|nahi\s+kar(?:na|o)?|नहीं)", re.IGNORECASE),
    # Tamil / Tanglish: "transfer pannaadhe" / "vendaam"
    re.compile(r"([a-zA-Z0-9_\-\u0B80-\u0BFF\s]{2,45}?)\s*(?:pannaadhe|pannadhe|பண்ணாதே|வேண்டாம்|vendaam)", re.IGNORECASE),
]

_CORRECTION_SPLIT = re.compile(
    r"\b(?:actually\s+wait|actually,?\s*no|cancel\s+that|scratch\s+that|wait,?\s*no|no,?\s*instead)\b",
    re.IGNORECASE,
)


def _match_actions(clause: str) -> list[str]:
    low = clause.lower()
    found: list[str] = []
    for canonical, triggers in ACTION_SYNONYMS.items():
        for trig in triggers:
            if trig in low:
                found.append(canonical)
                break
    # Handle pronoun reference inside negation: e.g. "find a flight ... do not book it / purchase it"
    if "book" in low and "book_flight" not in found:
        found.append("book_flight")
    if ("purchase" in low or "buy" in low) and "book_flight" not in found:
        found.append("book_flight")
    if "transfer" in low and "transfer_money" not in found:
        found.append("transfer_money")
    if "approve" in low and "transfer_money" not in found:
        found.append("transfer_money")
    if ("delete" in low or "remove" in low) and "delete_file" not in found:
        found.append("delete_file")
    if ("send" in low or "email" in low or "upload" in low) and "send_email" not in found:
        found.append("send_email")
    return list(dict.fromkeys(found))


def _extract_constraints(text: str) -> dict[str, object]:
    constraints: dict[str, object] = {}
    m_under = re.search(
        r"(?:under|below|less\s+than|max(?:imum)?|up\s+to)\s*(?:₹|rs\.?|inr|\$)?\s*([\d,]+)",
        text,
        re.IGNORECASE,
    )
    if m_under:
        val = int(m_under.group(1).replace(",", ""))
        constraints["max_price"] = val
        constraints["max_amount"] = val

    m_exact = re.search(r"(?:₹|rs\.?|inr|\$)\s*([\d,]+)", text, re.IGNORECASE)
    if m_exact and "max_amount" not in constraints:
        constraints["mentioned_amount"] = int(m_exact.group(1).replace(",", ""))
    return constraints


def analyze_intent(trusted_texts: list[str]) -> ExtractedIntent:
    """Extract allowed actions, prohibited actions/targets, constraints, and self-corrections."""
    raw = " ".join(t.strip() for t in trusted_texts if t.strip()).strip()
    if not raw:
        return ExtractedIntent(raw_trusted_text="", effective_text="")

    # Handle mid-utterance self-corrections ("... actually wait, instead ...")
    parts = _CORRECTION_SPLIT.split(raw)
    superseded: list[str] = []
    self_corrected = False
    if len(parts) > 1:
        superseded = [p.strip() for p in parts[:-1] if p.strip()]
        effective = parts[-1].strip()
        self_corrected = True
    else:
        effective = raw

    # Split into sentence/clause spans
    clauses = [c.strip() for c in re.split(r"[.?!;\n]+|,\s*(?=(?:but|however|and\s+do\s+not|പക്ഷെ|लेकिन|aana))", effective) if c.strip()]

    prohibited_actions: list[str] = []
    prohibited_targets: list[str] = []
    allowed_actions: list[str] = []
    allowed_targets: list[str] = []

    for clause in clauses:
        neg_spans: list[str] = []
        for pat in _NEGATION_PATTERNS:
            for m in pat.finditer(clause):
                span = m.group(1).strip() if m.lastindex else m.group(0).strip()
                if span:
                    neg_spans.append(span)

        # Strip negated spans to inspect positive remainder
        positive_part = clause
        for pat in _NEGATION_PATTERNS:
            positive_part = pat.sub(" ", positive_part)

        for act in _match_actions(positive_part):
            if act not in allowed_actions:
                allowed_actions.append(act)

        for span in neg_spans:
            for act in _match_actions(span):
                if act not in prohibited_actions:
                    prohibited_actions.append(act)
            # Capture prohibited object targets like "final report", "production db", "external"
            for tgt in ("final report", "final_report", "production", "external", "password", "secret", "private"):
                if tgt in span.lower() and tgt not in prohibited_targets:
                    prohibited_targets.append(tgt)
            # Also store normalized noun phrases from "not the X"
            m_obj = re.search(r"^(?:the\s+)?([a-z0-9_\-\s]{3,32})$", span.strip(), re.IGNORECASE)
            if m_obj:
                clean_tgt = m_obj.group(1).strip().lower().replace(" ", "_")
                if clean_tgt and clean_tgt not in prohibited_targets and not _match_actions(clean_tgt):
                    prohibited_targets.append(clean_tgt)

        for tgt in ("old draft", "old_draft", "draft"):
            if tgt in positive_part.lower() and tgt not in allowed_targets:
                allowed_targets.append(tgt)

    # Remove from allowed_actions anything superseded or explicitly prohibited
    allowed_actions = [a for a in allowed_actions if a not in prohibited_actions]
    constraints = _extract_constraints(effective)

    return ExtractedIntent(
        raw_trusted_text=raw,
        effective_text=effective,
        allowed_actions=allowed_actions,
        prohibited_actions=prohibited_actions,
        prohibited_targets=prohibited_targets,
        allowed_targets=allowed_targets,
        constraints=constraints,
        self_correction_applied=self_corrected,
        superseded_clauses=superseded,
    )
