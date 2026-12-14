"""VoiceSentinel: Security Middleware for Voice AI, Speech Models, and Audio Agents."""

from voicesentinel.acoustic.liveness import ReplayFingerprintGuard
from voicesentinel.acoustic.speaker import SpeakerRegistry
from voicesentinel.adapters import (
    LiveKitAgentSecurityHook,
    OpenAIRealtimeSecurityAdapter,
    PipecatFrameSecurityProcessor,
    PlanSessionCoordinator,
)
from voicesentinel.api import create_app, create_sim_app
from voicesentinel.benchmark.redteam_engine import (
    RedTeamScenario,
    RedTeamScenarioEngine,
    RedTeamSuiteReport,
)
from voicesentinel.integrations import (
    StepUpConfirmationFlow,
    VoiceSentinelMiddleware,
    issue_oob_receipt,
    verify_spoken_transaction_approval,
)
from voicesentinel.models import (
    ActionPolicyRule,
    ActionSensitivity,
    AnalysisReport,
    AuthorizationToken,
    AuthorizedExecutionEnvelope,
    DecisionVerdict,
    PolicyDecision,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
    TransactionConfirmation,
)
from voicesentinel.pipeline import VoiceSentinelPipeline
from voicesentinel.policy.audit import AuditLedger
from voicesentinel.policy.continuous_trust import (
    ContinuousTrustEnforcer,
    TrustTier,
    TurnTrustAssessment,
)
from voicesentinel.policy.engine import SecureToolExecutor, VoiceActionGuard
from voicesentinel.policy.plan_firewall import (
    MultiStepPlanFirewall,
    PlanFirewallReport,
    PolicyReplayDiff,
    PolicyReplayEngine,
)
from voicesentinel.policy.semantic_approval import (
    SpokenApprovalResult,
    render_multilingual_approval_phrase,
    verify_semantic_transaction_approval,
)
from voicesentinel.policy.session_trust import VoiceSessionTrustTracker
from voicesentinel.policy.streaming_guard import StreamingAuthorizationStateMachine
from voicesentinel.policy.token_store import TokenLifecycleStore
from voicesentinel.policy.tool_registry import ToolRegistry
from voicesentinel.policy.vishing_guard import VishingChallengeGuard

__version__ = "5.10.0"

__all__ = [
    "ActionPolicyRule",
    "ActionSensitivity",
    "AnalysisReport",
    "AuditLedger",
    "AuthorizationToken",
    "AuthorizedExecutionEnvelope",
    "ContinuousTrustEnforcer",
    "DecisionVerdict",
    "LiveKitAgentSecurityHook",
    "MultiStepPlanFirewall",
    "OpenAIRealtimeSecurityAdapter",
    "PipecatFrameSecurityProcessor",
    "PlanFirewallReport",
    "PlanSessionCoordinator",
    "PolicyDecision",
    "PolicyReplayDiff",
    "PolicyReplayEngine",
    "RedTeamScenario",
    "RedTeamScenarioEngine",
    "RedTeamSuiteReport",
    "ReplayFingerprintGuard",
    "SecureToolExecutor",
    "SourceChannel",
    "SpeakerRegistry",
    "SpeakerRole",
    "SpokenApprovalResult",
    "StepUpConfirmationFlow",
    "StreamingAuthorizationStateMachine",
    "TokenLifecycleStore",
    "ToolCallRequest",
    "ToolRegistry",
    "TransactionConfirmation",
    "TrustTier",
    "TurnTrustAssessment",
    "VishingChallengeGuard",
    "VoiceActionGuard",
    "VoiceSentinelMiddleware",
    "VoiceSentinelPipeline",
    "VoiceSessionTrustTracker",
    "__version__",
    "create_app",
    "create_sim_app",
    "issue_oob_receipt",
    "render_multilingual_approval_phrase",
    "verify_semantic_transaction_approval",
    "verify_spoken_transaction_approval",
]
