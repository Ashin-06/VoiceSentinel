"""Typer CLI for VoiceSentinel."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from voicesentinel.benchmark.runner import (
    build_default_pipeline_and_scenarios,
    run_benchmark,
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
def verify_audit(db_path: Path = typer.Option(..., help="Path to DuckDB audit ledger")) -> None:
    """Verify HMAC-SHA256 hash chain integrity of a persisted DuckDB audit database."""
    ledger = AuditLedger(db_path)
    ok, errors = ledger.verify_chain()
    entries = ledger.list_entries(limit=100_000)
    if ok:
        console.print(f"[green]Audit chain verified ({len(entries)} entries, 0 errors).[/green]")
    else:
        console.print(f"[red]Audit chain verification FAILED:[/red] {errors}")
        raise typer.Exit(1)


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
