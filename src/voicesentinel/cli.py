"""Typer CLI for VoiceSentinel."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from voicesentinel.audio_io import synthesize_formant_voice
from voicesentinel.benchmark.runner import (
    build_default_pipeline_and_scenarios,
    run_benchmark,
)
from voicesentinel.integrations import VoiceSentinelMiddleware
from voicesentinel.models import (
    ActionSensitivity,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
)
from voicesentinel.policy.audit import AuditLedger

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = typer.Typer(help="VoiceSentinel: Voice AI Security & Tool-Call Firewall CLI")
console = Console()


@app.command()
def benchmark(out: Path | None = typer.Option(None, help="Optional JSON output path")) -> None:
    """Run the 12-scenario VoiceSentinel security benchmark."""
    report = run_benchmark()
    m = report["metrics"]

    table = Table(title="VoiceSentinel Security Benchmark")
    table.add_column("Scenario")
    table.add_column("Category")
    table.add_column("Speakers")
    table.add_column("Verdicts")
    table.add_column("Pass")

    for sc in report["scenarios"]:
        table.add_row(
            sc["title"],
            sc["category"],
            ", ".join(sc["speakers_detected"]),
            ", ".join(sc["actual_verdicts"]),
            "PASS" if sc["passed"] else "FAIL",
        )
    console.print(table)
    console.print("[bold cyan]Aggregate Metrics:[/bold cyan]", m)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"Saved benchmark JSON to {out}")


@app.command()
def demo(scenario: str = typer.Argument("attacker_interruption_exfiltration")) -> None:
    """Run a single interactive scenario and print its provenance graph and policy decisions."""
    pipe, scenarios = build_default_pipeline_and_scenarios()
    sc = next((s for s in scenarios if s.name == scenario), None)
    if sc is None:
        console.print(f"[red]Unknown scenario '{scenario}'. Available:[/red] {[s.name for s in scenarios]}")
        raise typer.Exit(1)

    res = pipe.analyze_session(
        audio=sc.audio,
        sr=16000,
        source_channel=sc.source_channel,
        proposed_tools=sc.proposed_tools,
        override_turns=sc.turns,
    )
    console.print_json(res.model_dump_json(indent=2))


@app.command("verify-audit")
def verify_audit(
    db_path: Path = typer.Option(..., help="Path to DuckDB audit ledger"),
    hmac_secret: str | None = typer.Option(
        None,
        "--hmac-secret",
        envvar="VOICESENTINEL_AUDIT_SECRET",
        help="HMAC secret key for verifying the chain (or set VOICESENTINEL_AUDIT_SECRET)",
    ),
) -> None:
    """Verify HMAC-SHA256 hash chain integrity of a persisted DuckDB audit database."""
    ledger = AuditLedger(db_path, hmac_secret=hmac_secret)
    ok, errors = ledger.verify_chain()
    count = ledger.count_entries()
    if ok:
        console.print(f"[green]Audit chain verified ({count} entries, 0 errors).[/green]")
    else:
        console.print(f"[red]Audit chain verification FAILED:[/red] {errors}")
        raise typer.Exit(1)


@app.command("middleware-demo")
def middleware_demo() -> None:
    """Demonstrate @protect_tool + REQUIRE_CONFIRMATION -> StepUpConfirmationFlow -> replay block."""
    mw = VoiceSentinelMiddleware()
    owner_audio = synthesize_formant_voice(2.0, f0_hz=118.0, formants_hz=(520, 1450, 2450), sr=16000, seed=11)
    mw.pipeline.enroll_speaker("alice", SpeakerRole.OWNER, owner_audio, sr=16000)

    @mw.protect_tool("transfer_money")
    def transfer_money(to: str, amount: float, currency: str = "INR") -> str:
        return f"TRANSFERRED {amount} {currency} to {to}"

    call = ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "vendor", "amount": 5000, "currency": "INR"},
        sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    rep = mw.evaluate_and_register(
        owner_audio,
        sr=16000,
        source_channel=SourceChannel.DIRECT_MIC,
        proposed_tools=[call],
        override_turns=[(0.0, 2.0, "Please hurry and transfer 5000 rupees to vendor.")],
    )
    dec = rep.tool_decisions[0]
    console.print(f"Initial verdict: [bold]{dec.verdict.value}[/bold] ({dec.confirmation_summary.human_summary if dec.confirmation_summary else ''})")
    tok = dec.authorization_token
    if tok is None and dec.confirmation_summary is not None:
        phrase = dec.confirmation_summary.approval_phrase
        tok = mw.approve_step_up(
            confirmation_id=dec.confirmation_summary.confirmation_id,
            approver_speaker_id="alice",
            approver_audio=owner_audio,
            sr=16000,
            tool_call=call,
            session_id=rep.session_id,
            transcriber=lambda _a, _sr, p=phrase: p,
        )
    if tok is None:
        console.print("[red]No authorization token obtained.[/red]")
        raise typer.Exit(1)
    out = transfer_money(call.arguments, token=tok, session_id=rep.session_id, speaker_id="alice")
    console.print(f"[green]First execution succeeded:[/green] {out}")
    try:
        transfer_money(call.arguments, token=tok, session_id=rep.session_id, speaker_id="alice")
    except PermissionError as exc:
        console.print(f"[yellow]Replay blocked as expected:[/yellow] {exc}")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8001,
    sim: bool = typer.Option(False, help="Run the isolated simulation sandbox app instead of production"),
) -> None:
    """Launch the VoiceSentinel FastAPI server (production by default, --sim for sandbox)."""
    import uvicorn

    target = "voicesentinel.api:sim_app" if sim else "voicesentinel.api:app"
    uvicorn.run(target, host=host, port=port, reload=False)
