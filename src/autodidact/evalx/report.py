"""Render the owner's single-file AUTODIDACT evaluation dashboard."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from autodidact.contracts import Alarm

from .history import EvaluationResult, EvaluationStore


@dataclass(frozen=True, slots=True)
class LedgerDigestEntry:
    """Small presentation record supplied by the append-only ledger."""

    at_ms: int
    kind: str
    summary: str

    def __post_init__(self) -> None:
        if isinstance(self.at_ms, bool) or not isinstance(self.at_ms, int):
            raise ValueError("digest timestamp must be an integer")
        if self.at_ms < 0:
            raise ValueError("digest timestamp cannot be negative")
        for name, value in (("kind", self.kind), ("summary", self.summary)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"digest {name} must be a nonblank string")


@dataclass(frozen=True, slots=True)
class SpeedTransitionStatus:
    """Small, presentation-only view of one runtime speed coordinator."""

    role: str
    device_count: int
    active_boundaries: int
    pending_devices: int
    transitioning_devices: int
    requests: int
    applications: int
    certified_reboots: int
    failures: int
    latest_target_speed_x: float | None
    pending_age_seconds: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("speed transition role must be nonblank")
        for name in (
            "device_count",
            "active_boundaries",
            "pending_devices",
            "transitioning_devices",
            "requests",
            "applications",
            "certified_reboots",
            "failures",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"speed transition {name} must be a nonnegative integer"
                )
        if self.device_count == 0:
            raise ValueError("speed transition device_count must be positive")
        for name in ("active_boundaries", "pending_devices", "transitioning_devices"):
            if getattr(self, name) > self.device_count:
                raise ValueError(f"speed transition {name} exceeds device_count")
        target = self.latest_target_speed_x
        if target is not None and (
            isinstance(target, bool)
            or not isinstance(target, (int, float))
            or not math.isfinite(float(target))
            or float(target) <= 0.0
        ):
            raise ValueError(
                "latest_target_speed_x must be finite and positive or None"
            )
        pending_age = self.pending_age_seconds
        if pending_age is not None and (
            isinstance(pending_age, bool)
            or not isinstance(pending_age, (int, float))
            or not math.isfinite(float(pending_age))
            or float(pending_age) < 0.0
        ):
            raise ValueError(
                "pending_age_seconds must be finite and nonnegative or None"
            )
        if pending_age is not None and self.pending_devices == 0:
            raise ValueError("pending_age_seconds requires at least one pending device")


def _timestamp(at_ms: int) -> str:
    return datetime.fromtimestamp(at_ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )


def _format_duration(duration_ms: int | None) -> str:
    if duration_ms is None:
        return "not reached"
    seconds = duration_ms / 1000
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{seconds / 60:.1f} min"


def _sparkline(
    values: Sequence[float], *, label: str, width: int = 560, height: int = 140
) -> str:
    if not values:
        return '<p class="empty">No evaluation history yet.</p>'
    finite = [float(value) for value in values if math.isfinite(value)]
    if len(finite) != len(values):
        raise ValueError("chart values must be finite")
    low, high = min(finite), max(finite)
    span = high - low
    left, right, top, bottom = 38.0, width - 12.0, 12.0, height - 28.0
    points: list[str] = []
    for index, value in enumerate(finite):
        x = (
            left
            if len(finite) == 1
            else left + index * (right - left) / (len(finite) - 1)
        )
        fraction = 0.5 if span == 0 else (value - low) / span
        y = bottom - fraction * (bottom - top)
        points.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(label, quote=True)}">'
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" />'
        f'<polyline points="{" ".join(points)}" />'
        f'<text x="2" y="{top + 5:.1f}">{high:.3g}</text>'
        f'<text x="2" y="{bottom + 5:.1f}">{low:.3g}</text>'
        f'<text x="{left}" y="{height - 5}">oldest</text>'
        f'<text x="{right - 34}" y="{height - 5}">latest</text>'
        "</svg>"
    )


def _goal_summary(results: Iterable[EvaluationResult]) -> list[tuple[str, int, int]]:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for result in results:
        for score in result.goal_families:
            totals[score.family][0] += score.successes
            totals[score.family][1] += score.attempts
    return [(family, values[0], values[1]) for family, values in sorted(totals.items())]


def render_dashboard(
    results: Sequence[EvaluationResult],
    *,
    alarms: Sequence[Alarm] = (),
    ledger_digest: Sequence[LedgerDigestEntry] = (),
    speed_transitions: Sequence[SpeedTransitionStatus] = (),
    title: str = "AUTODIDACT evaluation",
) -> str:
    """Return a self-contained, escaped HTML dashboard."""

    if not isinstance(title, str) or not title.strip():
        raise ValueError("dashboard title must be nonblank")
    ordered = sorted(results, key=lambda item: (item.started_at_ms, item.evaluation_id))
    speed_statuses = tuple(speed_transitions)
    if any(not isinstance(item, SpeedTransitionStatus) for item in speed_statuses):
        raise TypeError("speed_transitions must contain SpeedTransitionStatus values")
    latest = ordered[-1] if ordered else None
    escaped_title = html.escape(title)

    if latest is None:
        cards = '<p class="empty">No frozen-policy evaluations recorded.</p>'
    else:
        cards = "".join(
            (
                '<div class="card"><span>Stars reached</span>'
                f"<strong>{latest.stars_reached}</strong></div>",
                '<div class="card"><span>Boot to first star</span>'
                f"<strong>{_format_duration(latest.boot_to_star_ms)}</strong></div>",
                '<div class="card"><span>Goal verdict agreement</span>'
                f"<strong>{latest.verdict_agreement:.1%}</strong></div>",
                '<div class="card"><span>Act latency p99</span>'
                f"<strong>{latest.act_latency_p99_ms:.1f} ms</strong></div>",
                '<div class="card"><span>Place coverage</span>'
                f"<strong>{latest.place_graph_coverage:.1%}</strong></div>",
                '<div class="card"><span>Actor entropy</span>'
                f"<strong>{latest.actor_entropy:.3f}</strong></div>",
                '<div class="card"><span>Critical alarms</span>'
                f"<strong>{latest.unresolved_critical_alarms}</strong></div>",
            )
        )

    result_rows = "".join(
        "<tr>"
        f"<td>{html.escape(result.evaluation_id)}</td>"
        f"<td>{html.escape(result.policy_id)}</td>"
        f"<td>{result.seed}</td>"
        f"<td>{_timestamp(result.started_at_ms)}</td>"
        f"<td>{result.stars_reached}</td>"
        f"<td>{_format_duration(result.boot_to_star_ms)}</td>"
        f"<td>{result.verdict_agreement:.1%}</td>"
        f"<td>{result.act_latency_p99_ms:.1f} ms</td>"
        "</tr>"
        for result in reversed(ordered)
    )
    if not result_rows:
        result_rows = '<tr><td colspan="8" class="empty">No evaluations</td></tr>'

    goal_rows = "".join(
        "<tr>"
        f"<td>{html.escape(family)}</td>"
        f"<td>{successes}</td><td>{attempts}</td>"
        f"<td>{successes / attempts:.1%}</td>"
        "</tr>"
        for family, successes, attempts in _goal_summary(ordered)
    )
    if not goal_rows:
        goal_rows = '<tr><td colspan="4" class="empty">No goal attempts</td></tr>'

    alarm_rows = "".join(
        f'<li class="alarm{" critical" if alarm.severity.casefold() == "critical" else ""}">'
        f"<strong>{html.escape(alarm.tripwire)}</strong> "
        f"<span>{html.escape(alarm.severity)}</span>"
        f"<p>{html.escape(alarm.detail)}</p>"
        f"<small>Action: {html.escape(alarm.action_taken)}</small>"
        "</li>"
        for alarm in alarms
    )
    if not alarm_rows:
        alarm_rows = '<li class="empty">No alarms supplied.</li>'

    digest_rows = "".join(
        "<li>"
        f"<time>{_timestamp(entry.at_ms)}</time> "
        f"<strong>{html.escape(entry.kind)}</strong> "
        f"{html.escape(entry.summary)}"
        "</li>"
        for entry in sorted(ledger_digest, key=lambda item: item.at_ms, reverse=True)
    )
    if not digest_rows:
        digest_rows = '<li class="empty">No ledger digest supplied.</li>'

    speed_rows = "".join(
        "<tr"
        + (' class="speed-unhealthy"' if status.failures else "")
        + ">"
        + f"<td>{html.escape(status.role)}</td>"
        + (
            "<td>initial</td>"
            if status.latest_target_speed_x is None
            else f"<td>{float(status.latest_target_speed_x):g}x</td>"
        )
        + f"<td>{status.active_boundaries}/{status.device_count}</td>"
        + f"<td>{status.pending_devices}</td>"
        + (
            "<td>none</td>"
            if status.pending_age_seconds is None
            else f"<td>{float(status.pending_age_seconds):.1f} s</td>"
        )
        + f"<td>{status.transitioning_devices}</td>"
        + f"<td>{status.requests}</td>"
        + f"<td>{status.applications}</td>"
        + f"<td>{status.certified_reboots}</td>"
        + (
            f"<td><strong>UNHEALTHY &mdash; {status.failures} transition "
            f"failure{'s' if status.failures != 1 else ''}</strong></td>"
            if status.failures
            else '<td><strong class="speed-healthy">healthy</strong></td>'
        )
        + "</tr>"
        for status in speed_statuses
    )
    if not speed_rows:
        speed_rows = (
            '<tr><td colspan="10" class="empty">'
            "No runtime speed transition status supplied.</td></tr>"
        )

    stars_chart = _sparkline(
        [float(result.stars_reached) for result in ordered], label="Stars over time"
    )
    latency_chart = _sparkline(
        [result.act_latency_p99_ms for result in ordered], label="Act p99 latency"
    )
    generated = _timestamp(ordered[-1].started_at_ms) if ordered else "no data"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escaped_title}</title>
<style>
:root {{ color-scheme: dark; --bg:#101416; --panel:#182024; --ink:#edf4f1;
  --muted:#a7b6b0; --accent:#70d6a2; --danger:#ff837d; --line:#314039; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui,sans-serif; }}
main {{ width:min(1180px,94vw); margin:32px auto 64px; }}
h1,h2 {{ letter-spacing:-.02em; }} h1 {{ margin-bottom:2px; }}
.subtle,.empty,time,small {{ color:var(--muted); }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; }}
.card,section {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; }}
.card {{ padding:14px; }} .card span {{ display:block; color:var(--muted); font-size:12px; }}
.card strong {{ display:block; margin-top:5px; font-size:22px; }}
section {{ margin-top:18px; padding:18px; overflow:auto; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
.chart {{ width:100%; min-width:280px; }} .chart line {{ stroke:var(--line); }}
.chart polyline {{ fill:none; stroke:var(--accent); stroke-width:3; }} .chart text {{ fill:var(--muted); font-size:11px; }}
table {{ border-collapse:collapse; width:100%; }} th,td {{ padding:9px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
th {{ color:var(--muted); font-size:12px; }} ul {{ list-style:none; margin:0; padding:0; }}
li {{ padding:9px 0; border-bottom:1px solid var(--line); }} .alarm p {{ margin:4px 0; }}
.alarm.critical strong {{ color:var(--danger); }}
.speed-healthy {{ color:var(--accent); }}
.speed-unhealthy strong {{ color:var(--danger); }}
</style>
</head>
<body><main>
<h1>{escaped_title}</h1><p class="subtle">Latest recorded evaluation: {generated}</p>
<div class="cards">{cards}</div>
<section><h2>Progress</h2><div class="charts"><div>{stars_chart}</div><div>{latency_chart}</div></div></section>
<section><h2>Frozen-policy runs</h2><table><thead><tr><th>Evaluation</th><th>Policy</th><th>Seed</th><th>Started</th><th>Stars</th><th>First star</th><th>Agreement</th><th>Latency p99</th></tr></thead><tbody>{result_rows}</tbody></table></section>
<section><h2>Goal families</h2><table><thead><tr><th>Family</th><th>Successes</th><th>Attempts</th><th>Rate</th></tr></thead><tbody>{goal_rows}</tbody></table></section>
<section><h2>Emulator speed transitions</h2><table><thead><tr><th>Role</th><th>Latest target</th><th>Active boundaries</th><th>Pending</th><th>Pending age</th><th>Transitioning</th><th>Requests</th><th>Applications</th><th>Certified reboots</th><th>Health</th></tr></thead><tbody>{speed_rows}</tbody></table></section>
<section><h2>Alarm feed</h2><ul>{alarm_rows}</ul></section>
<section><h2>Ledger digest</h2><ul>{digest_rows}</ul></section>
</main></body></html>
"""


def write_dashboard(path: str | Path, content: str) -> None:
    """Atomically replace a dashboard so readers never observe a torn file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _load_json_array(path: Path | None) -> list[object]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON array in {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alarms-json", type=Path)
    parser.add_argument("--digest-json", type=Path)
    parser.add_argument("--title", default="AUTODIDACT evaluation")
    args = parser.parse_args(argv)

    alarms = tuple(
        Alarm.model_validate(item) for item in _load_json_array(args.alarms_json)
    )
    digest = tuple(
        LedgerDigestEntry(**item) for item in _load_json_array(args.digest_json)
    )
    content = render_dashboard(
        EvaluationStore(args.history).results(),
        alarms=alarms,
        ledger_digest=digest,
        title=args.title,
    )
    write_dashboard(args.output, content)
    print(f"wrote dashboard to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LedgerDigestEntry",
    "SpeedTransitionStatus",
    "render_dashboard",
    "write_dashboard",
]
