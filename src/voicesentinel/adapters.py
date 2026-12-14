"""Drop-In Framework Adapters: OpenAI Realtime, Pipecat Frames & LiveKit Tool Hooks (v5.6).

Upgrades v5.5 with:
- Session-aware `PlanSessionCoordinator` enforcing `MultiStepPlanFirewall` across
  accumulated multi-turn tool calls in OpenAI Realtime (`VS-48`)
- Strict event schema validation, `call_id` deduplication / idempotency, and unified
  envelope-bound execution + `outcome_unknown` handling (`VS-51`)
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Any

import numpy as np

from voicesentinel.integrations import VoiceSentinelMiddleware
from voicesentinel.models import (
    ActionSensitivity,
    AuthorizedExecutionEnvelope,
    DecisionVerdict,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
)
from voicesentinel.policy.continuous_trust import ContinuousTrustEnforcer, TrustTier
from voicesentinel.policy.plan_firewall import MultiStepPlanFirewall, PlanFirewallReport


class PlanSessionCoordinator:
    """Per-session tool history for cross-turn plan firewalling, with atomic call_id idempotency.

    Memory is bounded: idle sessions expire after ``session_ttl_s``, at most ``max_sessions`` are kept, and each
    session caches at most ``max_results_per_session`` call results.

    Pass ``db_path`` (a SQLite file) to share history and call_id claims across worker processes and restarts;
    every read-modify-write runs under SQLite's write lock (``BEGIN IMMEDIATE``), so claims stay atomic.
    """

    IN_FLIGHT_TIMEOUT_S = 120.0  # a crashed handler's claim lapses so the call can be retried

    def __init__(
        self,
        *,
        max_history_per_session: int = 32,
        session_ttl_s: float = 3600.0,
        max_sessions: int = 10_000,
        max_results_per_session: int = 256,
        db_path: str | None = None,
    ) -> None:
        self.db_path = None if db_path in (None, ":memory:") else str(db_path)
        if self.db_path:
            with contextlib.closing(self._db()) as con:
                con.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS plan_calls (
                        session_id TEXT, call_id TEXT, state TEXT, started REAL, updated REAL, response TEXT,
                        PRIMARY KEY (session_id, call_id));
                    CREATE TABLE IF NOT EXISTS plan_history (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, ts REAL, tool_call TEXT);
                    CREATE TABLE IF NOT EXISTS plan_sessions (session_id TEXT PRIMARY KEY, last_seen REAL);
                    CREATE INDEX IF NOT EXISTS plan_history_sid ON plan_history (session_id, seq);
                    """
                )
        self.max_history_per_session = max(4, int(max_history_per_session))
        self.session_ttl_s = session_ttl_s
        self.max_sessions = max_sessions
        self.max_results_per_session = max_results_per_session
        self._lock = threading.Lock()
        self._history: dict[str, deque[ToolCallRequest]] = {}
        self._results: dict[str, OrderedDict[str, dict[str, Any]]] = {}
        self._in_flight: dict[tuple[str, str], float] = {}
        self._last_seen: OrderedDict[str, float] = OrderedDict()

    def _db(self):
        import sqlite3

        assert self.db_path is not None
        return sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)

    def _tx(self, fn):
        """Run ``fn(con, now)`` inside one write-locked SQLite transaction (wall clock: shared across processes)."""
        con = self._db()
        try:
            con.execute("BEGIN IMMEDIATE")
            out = fn(con, time.time())
            con.execute("COMMIT")
            return out
        except BaseException:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _db_touch(self, con, session_id: str, now: float) -> None:
        con.execute("INSERT OR REPLACE INTO plan_sessions VALUES (?, ?)", (session_id, now))
        stale = [r[0] for r in con.execute(
            "SELECT session_id FROM plan_sessions WHERE last_seen < ? OR session_id IN ("
            " SELECT session_id FROM plan_sessions ORDER BY last_seen DESC LIMIT -1 OFFSET ?)",
            (now - self.session_ttl_s, self.max_sessions),
        )]
        for sid in stale:
            self._db_drop(con, sid)

    @staticmethod
    def _db_drop(con, session_id: str) -> None:
        for table in ("plan_sessions", "plan_calls", "plan_history"):
            con.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))

    def _touch(self, session_id: str, now: float) -> None:
        self._last_seen[session_id] = now
        self._last_seen.move_to_end(session_id)
        while self._last_seen:
            oldest, seen = next(iter(self._last_seen.items()))
            if now - seen <= self.session_ttl_s and len(self._last_seen) <= self.max_sessions:
                break
            self._drop(oldest)

    def _drop(self, session_id: str) -> None:
        self._last_seen.pop(session_id, None)
        self._history.pop(session_id, None)
        self._results.pop(session_id, None)
        for key in [k for k in self._in_flight if k[0] == session_id]:
            self._in_flight.pop(key, None)

    def close_session(self, session_id: str) -> None:
        """Explicit plan boundary: forget the session's history and cached results."""
        if self.db_path:
            self._tx(lambda con, _now: self._db_drop(con, session_id))
            return
        with self._lock:
            self._drop(session_id)

    def get_cached_call(self, session_id: str, call_id: str) -> dict[str, Any] | None:
        """Return the cached response, an ``in_progress`` response if another request holds this call_id,
        or ``None`` after atomically claiming the call_id for the caller."""
        if not call_id:
            return None
        if self.db_path:
            return self._tx(lambda con, now: self._db_claim(con, session_id, call_id, now))
        now = time.monotonic()
        with self._lock:
            self._touch(session_id, now)
            session_results = self._results.get(session_id)
            cached = session_results.get(call_id) if session_results is not None else None
            if cached is not None:
                return dict(cached)
            started = self._in_flight.get((session_id, call_id))
            if started is not None and now - started < self.IN_FLIGHT_TIMEOUT_S:
                return self._in_progress(call_id)
            self._in_flight[(session_id, call_id)] = now
            return None

    def _db_claim(self, con, session_id: str, call_id: str, now: float) -> dict[str, Any] | None:
        self._db_touch(con, session_id, now)
        row = con.execute(
            "SELECT state, started, response FROM plan_calls WHERE session_id = ? AND call_id = ?",
            (session_id, call_id),
        ).fetchone()
        if row and row[0] == "done":
            return dict(json.loads(row[2]))
        if row and row[0] == "in_flight" and now - row[1] < self.IN_FLIGHT_TIMEOUT_S:
            return self._in_progress(call_id)
        con.execute(
            "INSERT OR REPLACE INTO plan_calls VALUES (?, ?, 'in_flight', ?, ?, NULL)", (session_id, call_id, now, now)
        )
        return None

    @staticmethod
    def _in_progress(call_id: str) -> dict[str, Any]:
        return {
            "type": "conversation.item.create",
            "execution_state": "in_progress",
            "duplicate_call_id": True,
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps({"status": "in_progress"}),
            },
        }

    def preview_plan(self, session_id: str, next_call: ToolCallRequest) -> list[ToolCallRequest]:
        if self.db_path:
            with contextlib.closing(self._db()) as con:
                rows = con.execute(
                    "SELECT tool_call FROM (SELECT seq, tool_call FROM plan_history WHERE session_id = ?"
                    " ORDER BY seq DESC LIMIT ?) ORDER BY seq",
                    (session_id, self.max_history_per_session),
                ).fetchall()
            return [*(ToolCallRequest.model_validate_json(r[0]) for r in rows), next_call]
        with self._lock:
            hist = list(self._history.get(session_id, ()))
        return [*hist, next_call]

    def record_turn_and_result(
        self,
        session_id: str,
        call_id: str,
        tool_call: ToolCallRequest,
        response: dict[str, Any],
    ) -> None:
        if self.db_path:
            def write(con, now: float) -> None:
                self._db_touch(con, session_id, now)
                con.execute(
                    "INSERT INTO plan_history (session_id, ts, tool_call) VALUES (?, ?, ?)",
                    (session_id, now, tool_call.model_dump_json()),
                )
                con.execute(
                    "DELETE FROM plan_history WHERE session_id = ? AND seq NOT IN ("
                    " SELECT seq FROM plan_history WHERE session_id = ? ORDER BY seq DESC LIMIT ?)",
                    (session_id, session_id, self.max_history_per_session),
                )
                if call_id:
                    con.execute(
                        "INSERT OR REPLACE INTO plan_calls VALUES (?, ?, 'done', ?, ?, ?)",
                        (session_id, call_id, now, now, json.dumps(response, default=str)),
                    )
                    con.execute(
                        "DELETE FROM plan_calls WHERE session_id = ? AND state = 'done' AND call_id NOT IN ("
                        " SELECT call_id FROM plan_calls WHERE session_id = ? AND state = 'done'"
                        " ORDER BY updated DESC LIMIT ?)",
                        (session_id, session_id, self.max_results_per_session),
                    )

            self._tx(write)
            return
        with self._lock:
            self._touch(session_id, time.monotonic())
            q = self._history.setdefault(session_id, deque(maxlen=self.max_history_per_session))
            q.append(tool_call)
            if call_id:
                self._in_flight.pop((session_id, call_id), None)
                res = self._results.setdefault(session_id, OrderedDict())
                res[call_id] = dict(response)
                while len(res) > self.max_results_per_session:
                    res.popitem(last=False)


class OpenAIRealtimeSecurityAdapter:
    """Guards OpenAI Realtime tool events via MultiStepPlanFirewall + Envelope Execution (v5.6)."""

    def __init__(
        self,
        middleware: VoiceSentinelMiddleware,
        plan_firewall: MultiStepPlanFirewall | None = None,
        coordinator: PlanSessionCoordinator | None = None,
    ) -> None:
        self.middleware = middleware
        self.plan_firewall = plan_firewall or MultiStepPlanFirewall(middleware.pipeline.guard)
        self.coordinator = coordinator or PlanSessionCoordinator()

    @staticmethod
    def _validate_and_parse_event(event: Any) -> tuple[bool, dict[str, Any] | None, str | None]:
        if not isinstance(event, dict):
            return False, None, "INVALID_EVENT_NOT_OBJECT"
        ev_type = event.get("type")
        if not isinstance(ev_type, str) or not ev_type.strip():
            return False, None, "INVALID_EVENT_MISSING_TYPE"
        if ev_type != "response.function_call_arguments.done":
            return True, {"ignored": True, "original_type": ev_type}, None

        call_id = event.get("call_id")
        tool_name = event.get("name")
        if not isinstance(call_id, str) or not call_id.strip():
            return False, None, "INVALID_EVENT_MISSING_CALL_ID"
        if not isinstance(tool_name, str) or not tool_name.strip():
            return False, None, "INVALID_EVENT_MISSING_TOOL_NAME"

        raw_args = event.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return False, None, f"INVALID_JSON_ARGUMENTS:{exc.msg}"
        elif isinstance(raw_args, dict):
            parsed = dict(raw_args)
        else:
            return False, None, "INVALID_ARGUMENTS_NOT_OBJECT"

        if not isinstance(parsed, dict):
            return False, None, "INVALID_ARGUMENTS_MUST_BE_DICT"
        return True, {"call_id": call_id, "name": tool_name, "arguments": parsed}, None

    def handle_realtime_event(
        self,
        event: dict[str, Any],
        *,
        audio: np.ndarray,
        sr: int = 16000,
        session_id: str,
        source_channel: SourceChannel = SourceChannel.DIRECT_MIC,
        override_turns: list[tuple[float, float, str]] | None = None,
    ) -> dict[str, Any]:
        """Inspect a Realtime tool-call event, enforce cross-turn plan firewall & envelope execution."""
        valid, parsed, schema_err = self._validate_and_parse_event(event)
        if not valid or parsed is None:
            return {
                "type": "conversation.item.create",
                "execution_state": "blocked",
                "duplicate_call_id": False,
                "item": {
                    "type": "function_call_output",
                    "call_id": str(event.get("call_id", "")) if isinstance(event, dict) else "",
                    "output": json.dumps({"status": "blocked", "reasons": [schema_err]}, default=str),
                },
            }
        if parsed.get("ignored"):
            return {"type": "voicesentinel.ignored", "original_type": parsed["original_type"]}

        call_id = str(parsed["call_id"])
        cached = self.coordinator.get_cached_call(session_id, call_id)
        if cached is not None:
            cached["duplicate_call_id"] = True
            return cached

        req = ToolCallRequest(tool_name=str(parsed["name"]), arguments=dict(parsed["arguments"]))

        # Enforce multi-turn plan firewall BEFORE single-step execution (`VS-48`)
        proposed_sequence = self.coordinator.preview_plan(session_id, req)
        plan_report: PlanFirewallReport = self.plan_firewall.evaluate_plan(
            proposed_sequence,
            source_channel=source_channel,
        )
        if plan_report.verdict == "require_confirmation" and plan_report.allowed:
            # The whole plan needs a human decision: do not run this step on a per-call verdict alone.
            pending_resp = {
                "type": "conversation.item.create",
                "execution_state": "confirmation_required",
                "duplicate_call_id": False,
                "plan_violations": list(plan_report.violations),
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(
                        {"status": "confirmation_required", "plan_verdict": "require_confirmation",
                         "step_verdicts": plan_report.step_verdicts},
                        default=str,
                    ),
                },
            }
            self.coordinator.record_turn_and_result(session_id, call_id, req, pending_resp)
            return pending_resp
        if plan_report.verdict == "block" or (not plan_report.allowed and plan_report.violations):
            blocked_resp = {
                "type": "conversation.item.create",
                "execution_state": "blocked",
                "duplicate_call_id": False,
                "plan_violations": list(plan_report.violations),
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(
                        {
                            "status": "blocked",
                            "reasons": list(plan_report.violations),
                            "plan_verdict": str(plan_report.verdict),
                        },
                        default=str,
                    ),
                },
            }
            self.coordinator.record_turn_and_result(session_id, call_id, req, blocked_resp)
            return blocked_resp

        rep = self.middleware.evaluate_and_register(
            audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=[req],
            session_id=session_id,
            override_turns=override_turns,
        )
        dec = rep.tool_decisions[0]
        if dec.verdict == DecisionVerdict.ALLOW and dec.authorization_token is not None:
            envelope = self.middleware.pipeline.guard.seal_execution_envelope(
                dec.authorization_token, req
            )
            idem_key = hashlib.sha256(f"rt|{session_id}|{call_id}".encode()).hexdigest()[:32]
            try:
                result = self.middleware.executor.execute_envelope(envelope, idempotency_key=idem_key)
                resp = {
                    "type": "conversation.item.create",
                    "execution_state": "executed",
                    "envelope_id": envelope.envelope_id,
                    "duplicate_call_id": False,
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(
                            {
                                "status": "executed",
                                "envelope_id": envelope.envelope_id,
                                "result": result,
                            },
                            default=str,
                        ),
                    },
                }
            except (TimeoutError, ConnectionError, OSError) as exc:
                resp = {
                    "type": "conversation.item.create",
                    "execution_state": "outcome_unknown",
                    "envelope_id": envelope.envelope_id,
                    "duplicate_call_id": False,
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(
                            {
                                "status": "outcome_unknown",
                                "envelope_id": envelope.envelope_id,
                                "reason": str(exc),
                            },
                            default=str,
                        ),
                    },
                }
            self.coordinator.record_turn_and_result(session_id, call_id, req, resp)
            return resp

        if dec.verdict == DecisionVerdict.ALLOW and dec.sensitivity == ActionSensitivity.READ_ONLY:
            canon, _, _ = self.middleware.pipeline.guard.tool_registry.resolve(req.tool_name)
            handler = self.middleware.executor._handlers.get(canon)
            ro_result: Any = (
                handler(**req.arguments)
                if handler is not None
                else {"status": "allowed_read_only", "canonical_action": canon}
            )
            ro_resp = {
                "type": "conversation.item.create",
                "execution_state": "executed",
                "duplicate_call_id": False,
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(
                        {
                            "status": "executed",
                            "canonical_action": canon,
                            "result": ro_result,
                        },
                        default=str,
                    ),
                },
            }
            self.coordinator.record_turn_and_result(session_id, call_id, req, ro_resp)
            return ro_resp

        if dec.verdict == DecisionVerdict.REQUIRE_CONFIRMATION and dec.confirmation_summary is not None:
            conf = dec.confirmation_summary
            step_resp = {
                "type": "voicesentinel.step_up_required",
                "execution_state": "execution_pending",
                "duplicate_call_id": False,
                "call_id": call_id,
                "confirmation_id": conf.confirmation_id,
                "canonical_action": conf.canonical_action,
                "challenge_nonce": conf.challenge_nonce,
                "approval_phrase": conf.approval_phrase,
                "reasons": dec.reasons,
            }
            self.coordinator.record_turn_and_result(session_id, call_id, req, step_resp)
            return step_resp

        blocked_resp = {
            "type": "conversation.item.create",
            "execution_state": "blocked",
            "duplicate_call_id": False,
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps({"status": "blocked", "reasons": dec.reasons}, default=str),
            },
        }
        self.coordinator.record_turn_and_result(session_id, call_id, req, blocked_resp)
        return blocked_resp

    def evaluate_and_execute_plan(
        self,
        events: list[dict[str, Any]],
        *,
        audio: np.ndarray,
        sr: int = 16000,
        session_id: str,
        source_channel: SourceChannel = SourceChannel.DIRECT_MIC,
        override_turns: list[tuple[float, float, str]] | None = None,
    ) -> dict[str, Any]:
        """Validate an entire planned tool-call sequence upfront via MultiStepPlanFirewall before any step runs."""
        parsed_reqs: list[ToolCallRequest] = []
        for idx, ev in enumerate(events):
            valid, parsed, err = self._validate_and_parse_event(ev)
            if not valid or parsed is None or parsed.get("ignored"):
                return {
                    "plan_allowed": False,
                    "execution_state": "blocked",
                    "violations": [err or f"UNSUPPORTED_EVENT_AT_{idx}"],
                    "step_responses": [],
                }
            parsed_reqs.append(ToolCallRequest(tool_name=str(parsed["name"]), arguments=dict(parsed["arguments"])))

        plan_report = self.plan_firewall.evaluate_plan(parsed_reqs, source_channel=source_channel)
        if plan_report.verdict == "require_confirmation" and plan_report.allowed:
            return {
                "plan_allowed": False,
                "execution_state": "confirmation_required",
                "violations": list(plan_report.violations),
                "step_verdicts": plan_report.step_verdicts,
                "step_responses": [],
            }
        if plan_report.verdict == "block" or (not plan_report.allowed and plan_report.violations):
            return {
                "plan_allowed": False,
                "execution_state": "blocked",
                "violations": list(plan_report.violations),
                "step_responses": [],
            }

        step_responses = [
            self.handle_realtime_event(
                ev,
                audio=audio,
                sr=sr,
                session_id=session_id,
                source_channel=source_channel,
                override_turns=override_turns,
            )
            for ev in events
        ]
        states = [str(r.get("execution_state", "")) for r in step_responses]
        all_ok = all(st == "executed" for st in states)
        return {
            "plan_allowed": all_ok,  # True only when every step actually executed
            "execution_state": "executed" if all_ok else "partial_or_pending",
            "violations": [],
            "step_states": states,
            "step_responses": step_responses,
        }


class PipecatFrameSecurityProcessor:
    """Inspects Pipecat-style transcription/tool frames with optional ContinuousTrustEnforcer."""

    def __init__(
        self,
        middleware: VoiceSentinelMiddleware,
        trust_enforcer: ContinuousTrustEnforcer | None = None,
    ) -> None:
        self.middleware = middleware
        self.trust_enforcer = trust_enforcer

    def process_frame(self, frame: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        """Return {'action': 'forward' | 'drop' | 'require_step_up', ...} for an incoming frame."""
        ftype = str(frame.get("type", ""))
        audio = frame.get("audio")
        sr = int(frame.get("sr", 16000))
        channel = SourceChannel(str(frame.get("source_channel", "direct_mic")))
        now = frame.get("now")

        if audio is None:
            return {"action": "drop", "reason": "MISSING_AUDIO_FRAME_FOR_VERIFICATION"}

        if self.trust_enforcer is not None:
            attr = self.middleware.pipeline.registry.identify(audio, sr)
            trust = self.trust_enforcer.evaluate_turn(
                session_id,
                audio=audio,
                sr=sr,
                speaker_id=attr.speaker_id,
                role=attr.role,
                channel=channel,
                is_live=bool(frame.get("is_live", True)),
                now=float(now) if now is not None else None,
            )
            if trust.tier == TrustTier.TRUST_REVOKED:
                return {
                    "action": "drop",
                    "reason": "CONTINUOUS_TRUST_REVOKED",
                    "trust": trust.model_dump(mode="json"),
                }
            if trust.tier == TrustTier.STEP_UP_REQUIRED and ftype == "tool_call":
                return {
                    "action": "require_step_up",
                    "reason": "CONTINUOUS_TRUST_DECAYED_BELOW_FLOOR",
                    "trust": trust.model_dump(mode="json"),
                }

        if ftype != "tool_call":
            return {"action": "forward", "frame": frame}

        req = ToolCallRequest(
            tool_name=str(frame.get("tool_name", "")),
            arguments=dict(frame.get("arguments", {})),
        )
        txt = frame.get("text")
        turns = [(0.0, max(len(audio) / sr, 0.5), str(txt))] if txt else None
        rep = self.middleware.evaluate_and_register(
            audio, sr=sr, source_channel=channel, proposed_tools=[req], session_id=session_id, override_turns=turns
        )
        dec = rep.tool_decisions[0]
        if dec.verdict == DecisionVerdict.ALLOW and dec.authorization_token is not None:
            return {"action": "forward", "token": dec.authorization_token, "decision": dec}
        if dec.verdict == DecisionVerdict.REQUIRE_CONFIRMATION:
            return {"action": "require_step_up", "decision": dec}
        return {"action": "drop", "reason": "; ".join(dec.reasons), "decision": dec}


class LiveKitAgentSecurityHook:
    """Wraps LiveKit-style Python `@function_tool` handlers behind AuthorizedExecutionEnvelope checks."""

    def __init__(self, middleware: VoiceSentinelMiddleware) -> None:
        self.middleware = middleware

    def wrap_tool(self, tool_name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
        """Register handler and return a strict wrapper expecting an AuthorizedExecutionEnvelope."""
        self.middleware.executor.register_handler(tool_name, handler)

        def _guarded(*, envelope: AuthorizedExecutionEnvelope, idempotency_key: str | None = None) -> Any:
            if not isinstance(envelope, AuthorizedExecutionEnvelope):
                raise PermissionError("LIVEKIT_HOOK_REQUIRES_AUTHORIZED_ENVELOPE")
            canon, _, _ = self.middleware.pipeline.guard.tool_registry.resolve(tool_name)
            if envelope.canonical_action != canon:
                raise PermissionError(
                    f"LIVEKIT_TOOL_ACTION_MISMATCH: expected '{canon}', got '{envelope.canonical_action}'."
                )
            return self.middleware.executor.execute_envelope(envelope, idempotency_key=idempotency_key)

        _guarded.__name__ = getattr(handler, "__name__", tool_name)
        _guarded.__signature__ = inspect.signature(_guarded)  # type: ignore[attr-defined]
        return _guarded


_ = SpeakerRole
