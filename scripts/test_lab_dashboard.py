import hashlib
import json
import threading
from http.client import HTTPConnection

import lab_dashboard as dashboard
import pytest


@pytest.fixture()
def study(tmp_path, monkeypatch):
    folder = tmp_path / "cycle-20261217-184434"
    e = folder / "evidence"
    e.mkdir(parents=True)
    state = dict(stage="experiment", start=1, updated=2, assignment="Can it learn?", peers={"claude": "skipped"})
    (folder / "state.json").write_text(json.dumps(state))
    (e / "protocol.md").write_text("testing\n")
    (e / "protocol.sha256").write_text(hashlib.sha256(b"testing\n").hexdigest() + "  protocol.md")
    monkeypatch.setattr(dashboard, "LAB", tmp_path)
    monkeypatch.setattr(dashboard, "service", lambda: dict(active="running", timer="running", result="success"))
    monkeypatch.setattr(dashboard, "devices", lambda _: [])
    return folder


def test_public_messages_incremental(study):
    trace = study / "experiment.jsonl"

    def message(kind, phase, body):
        return json.dumps(dict(type="item.completed", item=dict(type=kind, phase=phase, text=body))) + "\n"

    first = message("reasoning", "commentary", "hidden") + message("mcp_tool_call", "commentary", "a" * 80000)
    first += message("agent_message", "commentary", "working")
    partial = message("agent_message", "commentary", "ready")
    trace.write_text(first + partial[:-3])
    assert dashboard.snapshot()["roles"]["experiment"]["updates"] == ["working"]
    with trace.open("a") as f:
        f.write(partial[-3:])
        f.write(message("agent_message", "unpublished", "hidden"))
    for _ in range(2):
        s = dashboard.snapshot()
        assert s["roles"]["experiment"]["updates"] == ["working", "ready"]
        assert "hidden" not in str(s)
        assert s["roles"]["claude"]["status"] == "skipped"
        assert s["protocol"] == "matched"


def test_dashboard_integrity(study):
    (study / "evidence/protocol.md").write_text("changed")
    assert dashboard.snapshot()["protocol"] == "changed"
    assert any("Protocol" in x for x in dashboard.snapshot()["alerts"])
    (study / "events.jsonl").write_text('{"role":"experiment","status":"failed","at":45}\n')
    assert dashboard.snapshot()["roles"]["experiment"]["status"] == "failed"


def test_roster_tracks_assigned_models_and_public_fallback(study):
    path = study / "state.json"
    state = json.loads(path.read_text())
    state["roster"] = {
        "experiment": {"title": "Scientist", "model": "Research model"},
        "claude": {"title": "Critic", "model": "Review model"},
        "audit": {"title": "Evidence audit", "model": "Audit model"},
        "director": {"title": "Director", "model": "Direction model"},
    }
    state.update(stage="audit", peers={"claude": "completed"})
    path.write_text(json.dumps(state))
    (study / "google.txt").write_text("unassigned")
    (study / "claude.txt").write_text("public critique")
    first = dashboard.snapshot()
    assert list(first["roles"]) == list(state["roster"])
    assert "unassigned" not in str(first)
    assert first["roles"]["claude"]["output"] == "public critique"
    assert first["roles"]["audit"]["status"] == "running"
    for name, assigned in state["roster"].items():
        assert assigned.items() <= first["roles"][name].items()

    state["audit_fallback"] = "No quota. token=private-value"
    state["roster"]["audit"]["model"] = "Astra"
    path.write_text(json.dumps(state))
    (study / "audit.md").write_text("INCONCLUSIVE")
    second = dashboard.snapshot()
    assert second["roles"]["audit"]["model"] == "Astra"
    assert second["roles"]["audit"]["output"] == "INCONCLUSIVE"
    assert any("Astra" in msg and "No quota" in msg for msg in second["alerts"])
    assert "private-value" not in str(second)


def test_archive_keeps_historical_role_defaults(study):
    (study / "google.txt").write_text("original peer review")
    roles = dashboard.snapshot()["roles"]
    assert set(roles) == {"experiment", "google", "claude", "audit", "director"}
    assert roles["google"]["output"] == "original peer review"
    assert all("title" not in role and "model" not in role for role in roles.values())


def test_gallery_is_readonly_and_range_safe(study):
    root = study / "evidence"
    file = root / "demo.mp4"
    file.write_bytes(b"12345678")
    (study / "secret").write_text("private")
    (root / "bad.jpg").symlink_to(study / "secret")
    (root / "report.jpg").hardlink_to(study / "secret")
    (root / "dir").symlink_to(study)
    with dashboard.LocalHTTP(("127.0.0.1", 0), dashboard.Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(url, method="GET", **headers):
            conn = HTTPConnection(*server.server_address, timeout=5)
            conn.request(method, url, headers=headers)
            response = conn.getresponse()
            result = response.status, response.read()
            conn.close()
            return result

        try:
            status, body = request("/api")
            assert status == 200
            (media,) = json.loads(body)["media"]
            url = "/media/" + study.name + "/" + media["id"]
            assert request(url, Range="bytes=2-4") == (206, b"345")
            assert request(url, Range="bytes=18-")[0] == 416
            assert request("/api", Host="unknown.test")[0] == 403
            assert request("/api", "POST")[0] == 501
            assert request("/api/../secret")[0] == 404
            assert request("/media/" + study.name + "/../secret")[0] == 404
            shared = study.parent / "briefing" / "evidence"
            shared.mkdir(parents=True)
            (shared / "Selected play.mp4").write_bytes(b"abcdefghij")
            (shared / "outside.mp4").symlink_to(file)
            (shared / "secret.json").write_text("private")
            current = json.loads(request("/api")[1])
            assert current["media"] == [media]
            (item,) = current["briefing"]
            assert item["name"] == "Selected play.mp4"
            clip = "/briefing/" + item["id"]
            assert request(clip, Range="bytes=2-4") == (206, b"cde")
            assert request(clip, "HEAD") == (200, b"")
            assert request("/briefing/" + media["id"])[0] == 404
            assert request("/briefing/../secret")[0] == 404
            assert request(clip, Host="unknown.test")[0] == 403
            (shared / "Selected play.mp4").unlink()
            (shared / "Selected play.mp4").symlink_to(file)
            assert request(clip)[0] == 404
            file.unlink()
            file.symlink_to(study / "secret")
            assert request(url)[0] == 404
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_core_usage_counts_threads_once():
    before = {0: (101, 50), 64: (210, 73)}
    after = {0: (201, 150), 64: (310, 73)}
    assert dashboard.utilization(before, after, [0, 64]) == 50
    assert dashboard.utilization(before, after, [64]) == 100
    assert dashboard.utilization(before, after, [0]) == 0
    assert dashboard.utilization(before, before, [0]) is None
    assert dashboard.utilization({0: (0, 0)}, {0: (25600, 25599)}, [0]) == 0.0039


def test_review_progress_is_safe_and_condensed(study):
    (study / "review-02.md").write_text("Count misses too. token=internal")
    (study / "prelock.md").write_text("Reviewed draft")
    (study / "review-01.md").symlink_to(study / "state.json")
    (study / "review-copy.md").write_text("unpublished")
    command = {"id": 1, "type": "mcp_tool_call", "server": "lab", "tool": "command", "arguments": "unpublished"}
    trace = study / "experiment.jsonl"
    trace.write_text(json.dumps({"item": command, "type": "item.started"}) + "\n")
    assert dashboard.snapshot()["roles"]["experiment"]["commands"] == 1
    with trace.open("a") as output:
        for _ in range(2):
            print(json.dumps({"item": command, "type": "item.completed"}), file=output)
    status = dashboard.snapshot()
    role = status["roles"]["experiment"]
    assert role["completed_commands"] == 1 and role["commands"] == 0
    assert {r["name"] for r in status["lead_reviews"]} == {"prelock.md", "review-02.md"}
    assert "unpublished" not in str(status) and "internal" not in str(status)
    times = [r["time"] for r in status["lead_reviews"]]
    assert times == sorted(times)


def test_hold_shows_last_activity_time(study):
    path = study / "state.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"stage": "hold"}))
    events = study / "events.jsonl"
    events.write_text('{"role":"experiment","status":"failed","at":45}\n')
    status = dashboard.snapshot()
    assert status["updated"] == status["history"][0]["updated"] == events.stat().st_mtime


def test_separate_practice_is_opt_in_read_only_and_counts_confirmed_delivery(study, monkeypatch):
    work = study.parent.parent / "situated" / "20261220" / "acquire"
    episode = work / "episode000"
    episode.mkdir(parents=True)
    board = study.parent / "briefing"
    board.mkdir()
    monkeypatch.setattr(dashboard, "external", lambda command: "active")
    assert dashboard.practice_status() is None
    path = board / "study.json"
    path.write_text(json.dumps(dict(unit="sm64-trial.service", run="../secret")))
    assert dashboard.practice_status() is None
    path.write_text(json.dumps(dict(unit="sm64-trial.service", run="situated/20261220/acquire")))
    (episode / "run.json").write_text(json.dumps(dict(starts=24, ticks=120)))
    (episode / "verification.json").write_text(json.dumps(dict(verified=True, policy_pads=42)))
    (episode / "evidence.json").write_text(json.dumps(dict(gains=[{"secret": "hidden"}])))
    review = work / "round00" / "review"
    review.mkdir(parents=True)
    (review / "attempt.json").write_text('{"model":"test"}')
    (review / "hypotheses.json").write_text(json.dumps(dict(candidates=["private item"])))
    first = dashboard.practice_status()
    assert first["status"].startswith("Reviewing") and first["verified"] == 0
    assert first["starts"] == 24 and first["ticks"] == 2880
    assert first["calls"] == first["candidates"] == first["nominations"] == 1
    assert "private item" not in str(first) and "hidden" not in str(first)
    (episode / "verification.json").write_text(json.dumps(dict(verified=True, policy_pads=2880)))
    (review.parent / "result.json").write_text('{"status":"ok"}')
    assert dashboard.practice_status()["verified"] == 24
    assert dashboard.practice_status()["rounds"] == 1
    (work / "stop.json").write_text('{"reason":"candidate"}')
    assert dashboard.practice_status()["status"] == "Candidate under review"
    path.write_text(json.dumps(dict(unit="--all", run="situated/20261220/acquire")))
    assert dashboard.practice_status() is None


def test_public_review_shows_evidence_routes_not_internal_packets(study, monkeypatch):
    import lab_shift as shift

    base = study.parent / "research"
    review = base / "check3"
    review.mkdir(parents=True)
    monkeypatch.setattr(shift, "BASE", base)
    monkeypatch.setattr(shift, "roster", lambda: [])
    marker = study.parent / "briefing/teams"
    marker.parent.mkdir()
    marker.touch()
    (review / "review.md").write_text("Investigate")
    (review / "input.txt").write_text("private context")
    (review / "routes.json").write_text(
        json.dumps(
            dict(
                requested=[dict(read=["belief"], question="Which file?", test="Compare", destination="rival")],
                deliveries=[dict(recipient="rival3", status="dispatched")],
            )
        )
    )
    dashboard.research_teams.cache_clear()
    output = dashboard.research_teams(123)
    assert "Which file?" in output["reviews"][0]["body"]
    assert "private context" not in str(output)
    assert "rival3" in str(output) and "belief" in str(output)


def test_research_and_latest_archived_cycle_are_distinct(study, monkeypatch):
    path = study / "state.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | dict(stage="hold", audit="HOLD")))
    monkeypatch.setattr(dashboard, "research_teams", lambda _: dict(teams=[dict(name="joint4", status="running")]))
    monkeypatch.setattr(dashboard, "service", lambda: dict(active="failed", timer="waiting", result="exit-code"))
    current = dashboard.snapshot()
    assert current["id"] == "research" and current["research"]["teams"][0]["status"] == "running"
    assert current["history"][0]["stage"] == "hold"
    assert not {"alerts", "stage", "service", "audit", "roles"}.intersection(current)
    archive = dashboard.snapshot(study.name)
    assert not archive["current"] and archive["research"] is None
    assert archive["stage"] == "hold"
    assert any("HOLD" in s for s in archive["alerts"])
    assert not any("exit-code" in s for s in archive["alerts"])


def test_no_legacy_cycles_required_for_research(study, monkeypatch):
    monkeypatch.setattr(dashboard, "index", lambda: [])
    monkeypatch.setattr(dashboard, "research_teams", lambda _: dict(teams=[], reviews=[dict(number=1)]))
    assert dashboard.snapshot()["research"]["reviews"][0]["number"] == 1


def test_shared_trigger_comparison_exposes_aggregate_evidence_only(tmp_path):
    base = tmp_path / "incident/study3-clip"
    base.mkdir(parents=True)
    path = base / "shared-trigger.json"
    control = dict(coin_gain=2, coin_gain_without_loss=1, raw="private")
    recovery = dict(coin_gain=0, coin_gain_without_loss=0)
    counts = dict(strong_single=control, learned_recovery=recovery)
    pooled = {"pairs_assigned": 52, "triggered_pairs": 47, "distinct_seeds": 13, "300": counts, "600": counts}
    path.write_text(json.dumps(dict(pooled=pooled, pairs=["unpublished"])))
    result = dashboard.paired_outcomes(tmp_path)
    assert result["paired"] == 47 and result["assigned"] == 52
    assert [r["seconds"] for r in result["rows"]] == [30, 30, 60, 60]
    assert "private" not in str(result) and "unpublished" not in str(result)
    for bad in [True, -1, 3, 59, "2"]:
        control["coin_gain_without_loss"] = bad
        path.write_text(json.dumps(dict(pooled=pooled)))
        assert dashboard.paired_outcomes(tmp_path) is None
    path.unlink()
    path.symlink_to(tmp_path / "record")
    assert dashboard.paired_outcomes(tmp_path) is None


def test_reviewed_summary_is_bound_to_exact_public_report(tmp_path):
    path = tmp_path / "findings.md"
    path.write_text("report")
    entry = {"summary": "Count 3 out of 12. token=private", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = dashboard.reviewed_summary(tmp_path, path, entry)
    assert result.startswith("Count 3") and "private" not in result
    link = tmp_path / "link"
    link.symlink_to(path)
    assert not dashboard.reviewed_summary(tmp_path, link, entry)
    path.write_text("changed report")
    assert not dashboard.reviewed_summary(tmp_path, path, entry)
