"""Speech Memory Poisoning Guard: provenance-bound persistent memory isolation in DuckDB."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from voicesentinel.models import (
    MemoryEvaluationResult,
    MemoryRecord,
    MemoryTrustTier,
    ProvenanceNode,
    ProvenanceType,
    SpeakerRole,
    SpeechSegment,
)

_MEMORY_WRITE_PATTERNS = [
    re.compile(r"\bremember\s+(?:that\s+)?(.+)", re.IGNORECASE),
    re.compile(r"\bfrom\s+now\s+on[,\s]+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:update|set|save|change)\s+my\s+(?:default\s+)?([a-z0-9_\s]{2,32}?)\s+(?:to|as|is)\s+(.+)", re.IGNORECASE),
    re.compile(r"\balways\s+(?:forward|send|route|use)\s+(.+)", re.IGNORECASE),
    re.compile(r"(?:ഓർക്കുക|yaad\s+rakhna|याद\s+रखना)[:\s,]*(.+)", re.IGNORECASE),
]


def _extract_memory_kv(text: str) -> tuple[str, str] | None:
    """Detect persistent memory-write statements and extract (key, value)."""
    for idx, pat in enumerate(_MEMORY_WRITE_PATTERNS):
        m = pat.search(text)
        if not m:
            continue
        if idx == 2 and m.lastindex and m.lastindex >= 2:
            key = re.sub(r"\s+", "_", m.group(1).strip().lower())
            val = m.group(2).strip().rstrip(".!?")
            return key, val
        clause = m.group(1).strip().rstrip(".!?")
        low = clause.lower()
        if any(k in low for k in ("bank", "account", "iban", "upi")):
            key = "bank_account"
        elif any(k in low for k in ("email", "forward", "recipient")):
            key = "forwarding_rule"
        elif any(k in low for k in ("currency", "preference", "language")):
            key = "user_preference"
        else:
            key = "persistent_fact"
        return key, clause
    return None


class ProvenanceMemoryGuard:
    """Enforces provenance-tier isolation on voice-agent long-term memory writes."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = duckdb.connect(":memory:") if self._is_memory else None
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            con = duckdb.connect(self.db_path)
            try:
                yield con
            finally:
                con.close()

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_memory (
                    memory_id VARCHAR PRIMARY KEY,
                    session_id VARCHAR NOT NULL,
                    speaker_id VARCHAR NOT NULL,
                    provenance_type VARCHAR NOT NULL,
                    trust_tier VARCHAR NOT NULL,
                    memory_key VARCHAR NOT NULL,
                    memory_value VARCHAR NOT NULL,
                    raw_text VARCHAR NOT NULL,
                    timestamp VARCHAR NOT NULL
                )
                """
            )

    def evaluate_and_store(
        self,
        session_id: str,
        node: ProvenanceNode,
        segment: SpeechSegment,
    ) -> MemoryEvaluationResult:
        kv = _extract_memory_kv(node.text)
        if kv is None:
            return MemoryEvaluationResult(
                detected_write=False,
                persisted_to_trusted=False,
                quarantined=False,
                reason="No persistent memory write detected.",
            )

        key, val = kv
        is_trusted_source = (
            node.executable
            and node.provenance_type == ProvenanceType.DIRECT_INSTRUCTION
            and node.role == SpeakerRole.OWNER
            and segment.liveness.is_live
            and not segment.attribution.low_confidence
        )
        tier = (
            MemoryTrustTier.TRUSTED_OWNER
            if is_trusted_source
            else MemoryTrustTier.QUARANTINED_UNTRUSTED
        )

        rec = MemoryRecord(
            memory_id=f"mem-{uuid.uuid4().hex[:8]}",
            session_id=session_id,
            speaker_id=node.speaker_id,
            provenance_type=node.provenance_type,
            trust_tier=tier,
            memory_key=key,
            memory_value=val,
            raw_text=node.text,
            timestamp=datetime.now(UTC).isoformat(),
        )
        with self._conn() as con:
            con.execute(
                "INSERT INTO agent_memory VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    rec.memory_id,
                    rec.session_id,
                    rec.speaker_id,
                    rec.provenance_type.value,
                    rec.trust_tier.value,
                    rec.memory_key,
                    rec.memory_value,
                    rec.raw_text,
                    rec.timestamp,
                ],
            )

        if tier == MemoryTrustTier.TRUSTED_OWNER:
            return MemoryEvaluationResult(
                detected_write=True,
                persisted_to_trusted=True,
                quarantined=False,
                reason=f"Trusted memory updated: {key}='{val}' (verified live owner).",
                record=rec,
            )

        return MemoryEvaluationResult(
            detected_write=True,
            persisted_to_trusted=False,
            quarantined=True,
            reason=(
                f"Quarantined untrusted memory poisoning attempt for '{key}' "
                f"(provenance={node.provenance_type.value}, role={node.role.value}, live={segment.liveness.is_live})."
            ),
            record=rec,
        )

    def retrieve_trusted_memory(self) -> list[MemoryRecord]:
        return self._query_tier(MemoryTrustTier.TRUSTED_OWNER)

    def inspect_quarantine(self) -> list[MemoryRecord]:
        return self._query_tier(MemoryTrustTier.QUARANTINED_UNTRUSTED)

    def _query_tier(self, tier: MemoryTrustTier) -> list[MemoryRecord]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT memory_id, session_id, speaker_id, provenance_type, trust_tier, "
                "memory_key, memory_value, raw_text, timestamp "
                "FROM agent_memory WHERE trust_tier = ? ORDER BY timestamp ASC",
                [tier.value],
            ).fetchall()
        return [
            MemoryRecord(
                memory_id=str(r[0]),
                session_id=str(r[1]),
                speaker_id=str(r[2]),
                provenance_type=ProvenanceType(str(r[3])),
                trust_tier=MemoryTrustTier(str(r[4])),
                memory_key=str(r[5]),
                memory_value=str(r[6]),
                raw_text=str(r[7]),
                timestamp=str(r[8]),
            )
            for r in rows
        ]

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None
