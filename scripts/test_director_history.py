import json

import pytest

from scripts.director_history import history


@pytest.fixture
def archive(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "lab").mkdir()
    (tmp_path / "docs/FAILED.md").write_text(
        "# Failures\n\n"
        "- **Visual observer (R1145)**\n"
        "  Perfect on source.\n"
        "  Missed all three race attempts.\n"
        "- Camera drift in replay.\n"
        "- **CAMERA** drift  in replay.\n\n"
        "A later correction spans\n"
        "several lines without bullets.\n"
    )
    rows = [
        dict(id="R657", claim="World model", numbers="3/12"),
        dict(id="R657", claim="Other branch", numbers="0/12"),
        dict(id="R658", claim="Correction to R657"),
        dict(id="R1145", result="Stopped before comparing movement and timing"),
    ]
    (tmp_path / "lab/results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "lab/decisions.jsonl").write_text(
        json.dumps(dict(id="D122", text="Retain the R1145 stop. Change prerequisite.", after="R1146")) + "\n"
    )
    return tmp_path


def test_bullet_and_paragraph_boundaries(archive):
    result = history(archive, "missed")
    assert result.startswith("docs/FAILED.md:3-5\n- **Visual observer")
    assert result.endswith("  Perfect on source.\n  Missed all three race attempts.")
    assert history(archive, "docs/FAILED.md:4") == history(archive, "docs/FAILED.md#L3-L5") == result
    assert history(archive, "several").startswith("docs/FAILED.md:9-10\nA later correction spans")
    assert history(archive, "camera drift") == "docs/FAILED.md:6\n- Camera drift in replay."


def test_id_match_precedes_cross_references_and_preserves_collisions(archive):
    result = history(archive, "r657", limit=2)
    assert "lab/results.jsonl:1\n" in result and "lab/results.jsonl:2\n" in result
    assert "3/12" in result and "0/12" in result and "R658" not in result
    assert "Other branch" in history(archive, "R657 lab/results.jsonl:2", limit=1)
    assert history(archive, "d122", limit=1).startswith("lab/decisions.jsonl:1\n")
    result = history(archive, "R1145")
    assert result.startswith("lab/results.jsonl:4\n")
    assert "docs/FAILED.md:3-5" in result and "Change prerequisite" in result


def test_changed_ledger_and_missing_archive(archive):
    assert history(archive, "shuffled-controls") == ""
    path = archive / "lab/results.jsonl"
    with path.open("a") as dest:
        dest.write(json.dumps(dict(id="R1147", result="Add shuffled controls.")) + "\n")
    assert history(archive, "shuffled_controls").startswith("lab/results.jsonl:5\n")
    assert history(archive, "controls", limit=0) == history(archive, "  ") == ""
    with pytest.raises(FileNotFoundError):
        history(archive / "missing", "controls")
