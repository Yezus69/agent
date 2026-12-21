import hashlib
import json

import pytest

from scripts.star_evidence import counts


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, **values):
    path.write_text(json.dumps(values))


def batch(base, number=1, name="from_blank", parent=None, *, campaign=True):
    p = base / f"round-{number:04d}/field/evidence" / name
    p.mkdir(parents=True)
    run = dict(
        blank=parent is None,
        starts=1,
        ticks=20,
        horizon=20,
        body_hours=20 / 36000,
        streaming_start=True,
        record_inputs=True,
    )
    if campaign:
        save = p / "sims/sim0/sm64_save_file.bin"
        save.parent.mkdir(parents=True)
        save.write_bytes(bytes(512))
        run.update(campaign_batch=str(p), final_save_sha256=[digest(save)])
    if parent:
        sha = digest(parent / "sims/sim0/sm64_save_file.bin")
        run.update(
            parent=dict(slot=0, batch=str(parent), sha256=sha, receipt_sha256=digest(parent / "verification.json")),
            initial_save_sha256=sha,
        )
    write(p / "run.json", **run)
    for filename in ("actions.npz", "wire.npz", "inputs.npy", "rgb.npy"):
        (p / filename).write_bytes(b"record")
    sha = {f: digest(p / f) for f in ("run.json", "actions.npz", "wire.npz")}
    write(
        p / "verification.json",
        verified=True,
        streaming_start=True,
        starts=1,
        ticks=20,
        body_hours=20 / 36000,
        policy_pads=20,
        wire_sends=21,
        wire_replies=21,
        sha256=sha,
        inputs_sha256=["0" * 64],
        rgb_sha256=["0" * 64],
    )
    return p


def claim(base, number=1, stars=1, *, later=False, completed=False):
    source = batch(base, number)
    field = source.parent
    write(field / "status.json", candidateStars=stars)
    (field / "candidate.md").write_text("Possible award on video.")
    reboot = batch(base, number + later, "reboot", source)
    audit = reboot.parents[2] / "audit"
    (audit / "evidence").mkdir(parents=True)
    (audit / "experiment.md").write_text("Independent review.")
    (audit / "evidence/findings.md").write_text("Reviewed both recordings.")
    write(
        audit / "experiment.usage.json",
        provider="google",
        model="gemini-4-neon-xhigh",
        tools=dict(command=1, image=1, read_file=1),
    )
    write(
        audit / "evidence/status.json",
        reviewedStars=stars,
        sourceRound=number,
        sourceBatch=source.name,
        rebootBatch=str(reboot.relative_to(base)) if later else reboot.name,
        completed=completed,
    )
    return source, reboot, audit


def test_only_complete_unaliased_field_batches_are_shown(tmp_path):
    path = batch(tmp_path, name="nested/initial", campaign=False)
    (path.parent / "link").symlink_to(path)
    fake = tmp_path / "round-0001/world/evidence"
    fake.mkdir(parents=True)
    (fake / "run.json").write_text("misplaced")
    assert counts(tmp_path) == dict(
        starts=1, batches=1, ticks=20, hours=20 / 36000, candidateStars=None, verifiedStars=0, finished=False, issues=[]
    )


@pytest.mark.parametrize("bad", ["partial", "unequal", "imported", "linked", "hardlink", "no verification"])
def test_invalid_receipts_excluded(tmp_path, bad):
    path = batch(tmp_path, campaign=False)
    v = path / "verification.json"
    if bad == "no verification":
        v.unlink()
    elif bad == "unequal":
        write(v, **(json.loads(v.read_text()) | dict(policy_pads=19)))
    elif bad in ("partial", "imported"):
        run = path / "run.json"
        changes = dict(horizon=21) if bad == "partial" else dict(initial_save="/outside")
        write(run, **(json.loads(run.read_text()) | changes))
        rec = json.loads(v.read_text())
        rec["sha256"]["run.json"] = digest(run)
        write(v, **rec)
    elif bad == "hardlink":
        (tmp_path / "copy").hardlink_to(path / "wire.npz")
    else:
        target = v.rename(tmp_path / "elsewhere")
        v.symlink_to(target)
    result = counts(tmp_path)
    assert result["batches"] == result["starts"] == result["ticks"] == 0 and result["issues"]


def test_requires_candidate_evidence_and_full_independent_review(tmp_path):
    source, reboot, audit = claim(tmp_path, later=True)
    assert counts(tmp_path)["verifiedStars"] == 1
    (audit / "experiment.usage.json").unlink()
    row = counts(tmp_path)
    assert row["candidateStars"] == 1 and not row["verifiedStars"] and row["issues"]
    (source.parent / "candidate.md").unlink()
    assert counts(tmp_path)["candidateStars"] is None


@pytest.mark.parametrize(
    "bad", ["changed save", "unrelated", "cross-campaign", "modified receipt", "symlink", "boolean"]
)
def test_review_does_not_legitimize_broken_lineage(tmp_path, bad):
    source, reboot, audit = claim(tmp_path)
    save = source / "sims/sim0/sm64_save_file.bin"
    if bad == "changed save":
        save.write_bytes(bytes([1]) * 512)
    elif bad == "modified receipt":
        with (source / "verification.json").open("a") as f:
            f.write("\n")
    elif bad == "symlink":
        save.symlink_to(save.rename(tmp_path / "elsewhere"))
    elif bad == "cross-campaign":
        foreign = batch(tmp_path / "foreign")
        batch(tmp_path, name="external", parent=foreign)
        assert counts(tmp_path)["starts"] == 2 and counts(tmp_path)["issues"]
        return
    else:
        status = audit / "evidence/status.json"
        other = batch(tmp_path, name="other")
        change = dict(sourceBatch=other.name) if bad == "unrelated" else dict(reviewedStars=True)
        write(status, **(json.loads(status.read_text()) | change))
    row = counts(tmp_path)
    assert row["verifiedStars"] == 0 and not row["finished"] and row["issues"]


def test_duplicate_and_decreasing_counts_are_not_progress(tmp_path):
    claim(tmp_path, 1, 3)
    claim(tmp_path, 2, 3)
    row = counts(tmp_path)
    assert row["candidateStars"] == row["verifiedStars"] == 3 and row["starts"] == 4
    claim(tmp_path, 3, 1)
    row = counts(tmp_path)
    assert row["verifiedStars"] == 3 and row["candidateStars"] == 1 and row["issues"] and not row["finished"]


def test_finish_needs_distinct_approval_for_exact_review(tmp_path):
    _, _, audit = claim(tmp_path, completed=True)
    status = audit / "evidence/status.json"
    assert not counts(tmp_path)["finished"]
    write(tmp_path / "approval.json", completed=True, round=1, auditSha256=digest(status))
    assert counts(tmp_path)["finished"]
    with status.open("a") as f:
        f.write("\n")
    assert not counts(tmp_path)["finished"]
