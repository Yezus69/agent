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


def reject(source, audit):
    field = source.parent
    findings = audit / "evidence/findings.md"
    findings.write_text("The HUD counter did not change after the animation.")
    (audit / "evidence/status.json").unlink()
    path = audit / "evidence/rejection.json"
    write(
        path,
        decision="rejected",
        sourceRound=int(field.parents[1].name[6:]),
        sourceBatch=source.name,
        statusSha256=digest(field / "status.json"),
        candidateSha256=digest(field / "candidate.md"),
        verificationSha256=digest(source / "verification.json"),
        findingsSha256=digest(findings),
    )
    return path


def test_only_complete_unaliased_field_batches_are_shown(tmp_path):
    path = batch(tmp_path, name="nested/initial", campaign=False)
    (path.parent / "link").symlink_to(path)
    fake = tmp_path / "round-0001/world/evidence"
    fake.mkdir(parents=True)
    (fake / "run.json").write_text("misplaced")
    assert counts(tmp_path) == dict(
        starts=1,
        batches=1,
        ticks=20,
        hours=20 / 36000,
        candidateStars=None,
        pendingStars=None,
        verifiedStars=0,
        finished=False,
        issues=[],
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


def test_rejection_resolves_only_that_round_and_preserves_prior_stars(tmp_path):
    claim(tmp_path)
    first, _, audit = claim(tmp_path, 2, 2, later=True)
    reject(first, audit)
    result = counts(tmp_path)
    assert result["candidateStars"] == 2 and result["verifiedStars"] == 1
    assert result["pendingStars"] is None and not result["issues"] and not result["finished"]
    _, _, other = claim(tmp_path, 4, 2)
    status = other / "evidence/status.json"
    saved = status.read_bytes()
    status.unlink()
    assert counts(tmp_path)["pendingStars"] == 2
    status.write_bytes(saved)
    result = counts(tmp_path)
    assert result["verifiedStars"] == 2 and result["pendingStars"] is None and not result["issues"]


def test_rejection_cannot_dispose_of_prior_unresolved_claim(tmp_path):
    _, _, older = claim(tmp_path, 1, 2)
    (older / "evidence/status.json").unlink()
    source, _, newer = claim(tmp_path, 2, 1)
    reject(source, newer)
    result = counts(tmp_path)
    assert result["pendingStars"] == 2 and result["candidateStars"] == 1
    assert not result["verifiedStars"] and not result["issues"]


def test_rejection_requires_no_reboot_but_must_match_declared_batch(tmp_path):
    source, reboot, audit = claim(tmp_path)
    reboot.rename(tmp_path / "excluded")
    write(source.parent / "status.json", candidateStars=1, sourceBatch=source.name)
    path = reject(source, audit)
    row = counts(tmp_path)
    assert row["batches"] == 1 and row["pendingStars"] is None and not row["issues"]
    unrelated = batch(tmp_path, name="unrelated")
    decision = json.loads(path.read_text())
    decision.update(sourceBatch=unrelated.name, verificationSha256=digest(unrelated / "verification.json"))
    write(path, **decision)
    row = counts(tmp_path)
    assert row["pendingStars"] == 1 and row["issues"]


@pytest.mark.parametrize(
    "bad",
    ["status", "candidate", "batch", "findings", "usage", "missing", "conflict", "alias", "origin", "path", "foreign"],
)
def test_invalid_rejection_cannot_clear_pending_claim(tmp_path, bad):
    source, _, audit = claim(tmp_path)
    status = audit / "evidence/status.json"
    positive = status.read_bytes()
    path = reject(source, audit)
    if bad in ("status", "candidate", "batch", "findings"):
        target = {
            "status": source.parent / "status.json",
            "candidate": source.parent / "candidate.md",
            "batch": source / "verification.json",
            "findings": audit / "evidence/findings.md",
        }[bad]
        with target.open("a") as f:
            f.write("\n")
    elif bad == "usage":
        write(audit / "experiment.usage.json", provider="google", model="wrong")
    elif bad == "missing":
        (audit / "experiment.md").unlink()
    elif bad == "conflict":
        status.write_bytes(positive)
    elif bad == "alias":
        path.symlink_to(path.rename(tmp_path / "elsewhere"))
    elif bad == "foreign":
        external, _, other = claim(tmp_path / "other")
        path.write_bytes(reject(external, other).read_bytes())
    else:
        change = {"sourceRound": True} if bad == "origin" else {"sourceBatch": str(source)}
        write(path, **(json.loads(path.read_text()) | change))
    result = counts(tmp_path)
    assert result["issues"] and result["verifiedStars"] == 0 and result["pendingStars"] == 1
