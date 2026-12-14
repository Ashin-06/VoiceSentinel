"""Plan state shared through SQLite must behave like one coordinator across separate processes."""

import multiprocessing as mp

from voicesentinel.adapters import PlanSessionCoordinator
from voicesentinel.models import ToolCallRequest


def _claim(db: str, q: "mp.Queue") -> None:
    res = PlanSessionCoordinator(db_path=db).get_cached_call("sess", "call-1")
    q.put("claimed" if res is None else res["execution_state"])


def test_only_one_worker_process_claims_a_call_id(tmp_path):
    db = str(tmp_path / "plan.sqlite")
    PlanSessionCoordinator(db_path=db)  # create schema once
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_claim, args=(db, q)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    results = sorted(q.get(timeout=5) for _ in procs)
    assert results == ["claimed", "in_progress", "in_progress", "in_progress"], results


def test_history_results_and_close_are_shared_across_instances(tmp_path):
    db = str(tmp_path / "plan.sqlite")
    worker_a, worker_b = PlanSessionCoordinator(db_path=db), PlanSessionCoordinator(db_path=db, max_results_per_session=2)
    call = ToolCallRequest(tool_name="transfer_money", arguments={"amount": 10})
    assert worker_a.get_cached_call("s", "c1") is None
    worker_a.record_turn_and_result("s", "c1", call, {"execution_state": "executed"})
    assert worker_b.get_cached_call("s", "c1")["execution_state"] == "executed"
    nxt = ToolCallRequest(tool_name="send_email", arguments={})
    plan = worker_b.preview_plan("s", nxt)
    assert [c.tool_name for c in plan] == ["transfer_money", "send_email"]
    for i in range(3):
        worker_b.record_turn_and_result("s", f"x{i}", call, {"execution_state": "executed"})
    assert worker_a.get_cached_call("s", "c1") is None  # trimmed to 2 results -> fresh claim
    worker_b.close_session("s")
    assert worker_a.preview_plan("s", nxt) == [nxt]
