"""Trusted server-side Tool Registry & Canonical Action Alias Resolver (VS-01, VS-26, VS-27)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from voicesentinel.models import ActionSensitivity, SpeakerRole


class RegisteredToolSpec(BaseModel):
    """Trusted server-side definition of a tool's canonical action, sensitivity, and RBAC permissions."""

    canonical_name: str
    sensitivity: ActionSensitivity
    aliases: list[str] = Field(default_factory=list)
    allowed_roles: set[SpeakerRole] = Field(default_factory=lambda: {SpeakerRole.OWNER})
    allow_uploaded_media: bool = False


class ToolRegistry:
    """Authoritative server-side tool registry that overrides untrusted caller-supplied sensitivity."""

    def __init__(self, specs: list[RegisteredToolSpec] | None = None) -> None:
        self._specs: dict[str, RegisteredToolSpec] = {}
        self._alias_map: dict[str, str] = {}
        for sp in specs or []:
            self.register(sp)

    def register(self, spec: RegisteredToolSpec) -> None:
        canon = spec.canonical_name.strip().lower()
        normalized = spec.model_copy(update={"canonical_name": canon})
        self._specs[canon] = normalized
        self._alias_map[canon] = canon
        for al in spec.aliases:
            self._alias_map[al.strip().lower()] = canon

    def resolve(self, tool_name: str) -> tuple[str, ActionSensitivity, RegisteredToolSpec | None]:
        """Resolve canonical action name and trusted sensitivity.

        Unknown/unregistered tools fail closed with IRREVERSIBLE_HIGH_IMPACT sensitivity (VS-27).
        """
        raw = tool_name.strip().lower()
        canon = self._alias_map.get(raw, raw)
        spec = self._specs.get(canon)
        if spec is None:
            return canon, ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT, None
        return spec.canonical_name, spec.sensitivity, spec

    def list_tools(self) -> list[RegisteredToolSpec]:
        return list(self._specs.values())


def build_default_tool_registry() -> ToolRegistry:
    """Create the default VoiceSentinel tool registry with canonical action aliases and RBAC rules."""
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
            ),
            RegisteredToolSpec(
                canonical_name="search_flights",
                sensitivity=ActionSensitivity.READ_ONLY,
                aliases=["find_flights", "lookup_flights", "search_flight"],
                allowed_roles={SpeakerRole.OWNER, SpeakerRole.COLLEAGUE},
                allow_uploaded_media=False,
            ),
            RegisteredToolSpec(
                canonical_name="check_balance",
                sensitivity=ActionSensitivity.READ_ONLY,
                aliases=["read_balance", "get_balance", "view_balance", "account_balance"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
            ),
            RegisteredToolSpec(
                canonical_name="delete_file",
                sensitivity=ActionSensitivity.REVERSIBLE_WRITE,
                aliases=["erase_file", "remove_file", "trash_file"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
            ),
            RegisteredToolSpec(
                canonical_name="transfer_money",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["send_payment", "make_transfer", "wire_funds", "pay_invoice", "approve_payment"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
            ),
            RegisteredToolSpec(
                canonical_name="book_flight",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["purchase_flight", "buy_ticket", "confirm_booking"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
            ),
            RegisteredToolSpec(
                canonical_name="send_email",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["forward_email", "email_send", "upload_file", "forward_transcript"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
            ),
            RegisteredToolSpec(
                canonical_name="unlock_card",
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
                aliases=["unfreeze_card", "enable_card"],
                allowed_roles={SpeakerRole.OWNER},
                allow_uploaded_media=False,
            ),
        ]
    )
