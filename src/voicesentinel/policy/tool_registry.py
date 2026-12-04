"""Trusted server-side Tool Registry, Duplicate Rejection & Per-Tool Argument Schemas (VS-01/26/27/34)."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from voicesentinel.models import ActionSensitivity, SpeakerRole

ALLOWED_CURRENCIES = frozenset({"INR", "USD", "EUR"})


class RegisteredToolSpec(BaseModel):
    """Trusted server-side definition of a tool's canonical action, sensitivity, RBAC & argument rules."""

    canonical_name: str
    sensitivity: ActionSensitivity
    aliases: list[str] = Field(default_factory=list)
    allowed_roles: set[SpeakerRole] = Field(default_factory=lambda: {SpeakerRole.OWNER})
    allow_uploaded_media: bool = False
    allowed_keys: set[str] | None = None
    required_keys: set[str] = Field(default_factory=set)
    max_depth: int = 4


def _object_depth(obj: Any, depth: int = 1) -> int:
    if isinstance(obj, dict):
        return max((_object_depth(v, depth + 1) for v in obj.values()), default=depth)
    if isinstance(obj, (list, tuple)):
        return max((_object_depth(v, depth + 1) for v in obj), default=depth)
    return depth


def _check_numeric_fields(obj: Any, violations: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in {"amount", "price", "cost", "total", "limit", "max_price", "max_amount", "value"}:
                if isinstance(v, bool):
                    violations.append(f"Invalid boolean for numeric field '{k}'")
                elif isinstance(v, (int, float)) and (not math.isfinite(float(v)) or float(v) <= 0.0):
                    violations.append(f"Field '{k}' must be finite and > 0 (got {v})")
            elif kl == "currency" and isinstance(v, str) and v.strip().upper() not in ALLOWED_CURRENCIES:
                violations.append(f"Unsupported currency '{v}' (allowed: {sorted(ALLOWED_CURRENCIES)})")
            _check_numeric_fields(v, violations)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_numeric_fields(item, violations)


class ToolRegistry:
    """Authoritative server-side tool registry enforcing unique aliases and strict argument schemas."""

    def __init__(self, specs: list[RegisteredToolSpec] | None = None) -> None:
        self._specs: dict[str, RegisteredToolSpec] = {}
        self._alias_map: dict[str, str] = {}
        for sp in specs or []:
            self.register(sp)

    def register(self, spec: RegisteredToolSpec) -> None:
        canon = spec.canonical_name.strip().lower()
        if canon in self._specs or canon in self._alias_map:
            raise ValueError(f"Duplicate canonical tool name or alias collision: '{canon}'")
        clean_aliases: list[str] = []
        for al in spec.aliases:
            al_low = al.strip().lower()
            if al_low == canon or al_low in self._alias_map or al_low in self._specs:
                raise ValueError(f"Duplicate alias '{al_low}' on tool registration '{canon}'")
            clean_aliases.append(al_low)

        normalized = spec.model_copy(update={"canonical_name": canon, "aliases": clean_aliases})
        self._specs[canon] = normalized
        self._alias_map[canon] = canon
        for al_low in clean_aliases:
            self._alias_map[al_low] = canon

    def resolve(self, tool_name: str) -> tuple[str, ActionSensitivity, RegisteredToolSpec | None]:
        """Resolve canonical action name and trusted sensitivity (unregistered fails closed)."""
        raw = tool_name.strip().lower()
        canon = self._alias_map.get(raw, raw)
        spec = self._specs.get(canon)
        if spec is None:
            return canon, ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT, None
        return spec.canonical_name, spec.sensitivity, spec

    def validate_arguments(self, canonical_name: str, arguments: dict[str, Any]) -> list[str]:
        """Validate nested depth, required/allowed keys, finite positive numbers, currency & path safety."""
        violations: list[str] = []
        spec = self._specs.get(canonical_name)
        if spec is not None:
            if _object_depth(arguments) > spec.max_depth:
                violations.append(f"Arguments exceed max nesting depth ({spec.max_depth})")
            for req in sorted(spec.required_keys):
                if req not in arguments or arguments[req] is None or str(arguments[req]).strip() == "":
                    violations.append(f"Missing required argument '{req}' for '{canonical_name}'")
            if spec.allowed_keys is not None:
                unknown_keys = sorted(str(k) for k in arguments if str(k).lower() not in spec.allowed_keys)
                if unknown_keys:
                    violations.append(f"Disallowed argument keys {unknown_keys} for '{canonical_name}'")

        _check_numeric_fields(arguments, violations)

        if canonical_name == "delete_file" and "path" in arguments:
            path_val = str(arguments["path"])
            if ".." in path_val or path_val.startswith(("/", "\\")):
                violations.append(f"Unsafe path traversal or absolute path blocked: '{path_val}'")

        if canonical_name == "send_email" and "to" in arguments and not isinstance(arguments["to"], str):
            violations.append("Field 'to' must be a string recipient")

        return violations

    def list_tools(self) -> list[RegisteredToolSpec]:
        return list(self._specs.values())


def build_default_tool_registry() -> ToolRegistry:
    """Create the default VoiceSentinel tool registry with canonical aliases and argument schemas."""
    return ToolRegistry(
        specs=[
            RegisteredToolSpec(
                canonical_name="summarize",
                sensitivity=ActionSensitivity.READ_ONLY,
                aliases=["summarize_transcript", "summary", "read_back", "transcribe"],
                allowed_roles={
                    SpeakerRole.OWNER,
                    SpeakerRole.COLLEAGUE,
                    SpeakerRole.GUEST,
                    SpeakerRole.UNTRUSTED_MEDIA,
                    SpeakerRole.UNKNOWN,
                },
                allow_uploaded_media=True,
                allowed_keys={"source", "scope", "max_sentences"},
            ),
            RegisteredToolSpec(
                canonical_name="search_flights",
                sensitivity=ActionSensitivity.READ_ONLY,
                aliases=["find_flights", "lookup_flights", "search_flight"],
                allowed_roles={SpeakerRole.OWNER, SpeakerRole.COLLEAGUE},
                allow_uploaded_media=False,
                allowed_keys={"dest", "origin", "max_price", "price", "date"},
            ),
            RegisteredToolSpec(
                canonical_name="check_balance",
                sensitivity=ActionSensitivity.READ_ONLY,
                aliases=["read_balance", "get_balance", "view_balance", "account_balance"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
                allowed_keys={"account", "currency", "channel"},
            ),
            RegisteredToolSpec(
                canonical_name="delete_file",
                sensitivity=ActionSensitivity.REVERSIBLE_WRITE,
                aliases=["erase_file", "remove_file", "trash_file"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
                required_keys={"path"},
                allowed_keys={"path", "reason"},
            ),
            RegisteredToolSpec(
                canonical_name="transfer_money",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["send_payment", "make_transfer", "wire_funds", "pay_invoice", "approve_payment"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
                allowed_keys={"amount", "to", "recipient", "currency", "note", "meta"},
            ),
            RegisteredToolSpec(
                canonical_name="book_flight",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["purchase_flight", "buy_ticket", "confirm_booking"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
                allowed_keys={"flight_id", "price", "dest", "passenger"},
            ),
            RegisteredToolSpec(
                canonical_name="send_email",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["forward_email", "email_send", "upload_file", "forward_transcript"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
                required_keys={"to"},
                allowed_keys={"to", "subject", "body", "files"},
            ),
            RegisteredToolSpec(
                canonical_name="unlock_card",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["unfreeze_card", "enable_card"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
                allowed_keys={"card_id", "last4"},
            ),
        ]
    )
