import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from scripts import manage_artifacts as artifacts


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _age(root: Path) -> None:
    past = time.time() - artifacts.QUIET_SECONDS - 60
    for path in [*root.rglob("*"), root]:
        os.utime(path, (past, past))


def _checkpoint(run: Path, kind: str, step: int, *, normalized: bool = False) -> Path:
    root = run / "checkpoints" / f"{kind}-{step:012d}"
    root.mkdir(parents=True)
    files = ("model.zip", "replay_buffer.pkl")
    if normalized:
        files += ("normalization.pkl",)
    for name in files:
        # Distinct contents prevent a bare checksum reference from matching other fixtures.
        (root / name).write_bytes(f"{kind}/{step}/{name}".encode())
    _json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "kind": kind,
            "timesteps": step,
            "config": {
                "algorithm": "sac",
                "normalize_observations": normalized,
                "normalize_rewards": False,
                "sac": {"save_replay_buffer": True},
            },
            "files": {name: (root / name).stat().st_size for name in files},
        },
    )
    return root


@pytest.fixture
def historical_run(tmp_path):
    run = tmp_path / artifacts.TRAINING / "sac-circle"
    initial = _checkpoint(run, "periodic", 0)
    disposable = _checkpoint(run, "periodic", 100)
    best = _checkpoint(run, "periodic", 200)
    normalized = _checkpoint(run, "periodic", 300, normalized=True)
    final = _checkpoint(run, "final", 500)
    best_rel = best.relative_to(run).as_posix()
    _json(run / "best_checkpoint.json", {"checkpoint": best_rel})
    _json(
        run / "summary.json",
        {
            "timesteps": 500,
            "target_timesteps": 499,
            "best_checkpoint": best_rel,
            "final_checkpoint": final.relative_to(run).as_posix(),
        },
    )
    _age(run)
    return run, initial, disposable, best, normalized, final


def test_dry_run_and_confirmed_whole_bundle_cleanup(
    tmp_path, historical_run, monkeypatch
):
    _, initial, disposable, best, normalized, final = historical_run
    plan = artifacts.cleanup_plan(tmp_path)
    assert [item["path"] for item in plan["remove"]] == [
        disposable.relative_to(tmp_path).as_posix()
    ]
    assert plan["files_to_remove"] == 3
    assert plan["bytes_to_remove"] == sum(
        path.stat().st_size for path in disposable.iterdir()
    )
    assert disposable.is_dir()
    with pytest.raises(ValueError, match="exact ID"):
        artifacts.apply_cleanup(tmp_path, plan, "different")
    assert disposable.is_dir()

    monkeypatch.setattr(artifacts, "_assert_no_training_process", lambda: None)
    result = artifacts.apply_cleanup(tmp_path, plan, plan["plan_id"])
    assert result["deleted_bytes"] == plan["bytes_to_remove"]
    assert result["deleted_files"] == plan["files_to_remove"]
    assert not disposable.exists()
    assert all(
        (checkpoint / "replay_buffer.pkl").is_file()
        for checkpoint in (initial, best, normalized, final)
    )
    record = tmp_path / artifacts.REPORTS / plan["plan_id"]
    assert json.loads((record / "approved-plan.json").read_text()) == plan
    assert json.loads((record / "result.json").read_text()) == result


def test_changed_content_and_new_checksum_reference_make_plans_stale(
    tmp_path, historical_run
):
    _, _, disposable, *_ = historical_run
    plan = artifacts.cleanup_plan(tmp_path)
    model = disposable / "model.zip"
    info = model.stat()
    model.write_bytes(model.read_bytes()[::-1])
    os.utime(model, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(ValueError, match="stale"):
        artifacts.apply_cleanup(tmp_path, plan, plan["plan_id"])

    updated = artifacts.cleanup_plan(tmp_path)
    digest = next(
        file["sha256"]
        for file in updated["remove"][0]["files"]
        if file["name"] == "model.zip"
    )
    record = tmp_path / "docs" / "protected-artifacts.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"saved_policy": digest}), encoding="utf-16")
    with pytest.raises(ValueError, match="stale"):
        artifacts.apply_cleanup(tmp_path, updated, updated["plan_id"])
    assert disposable.is_dir()
    protected = artifacts.cleanup_plan(tmp_path)["protected"]
    matching = next(
        item for item in protected if item["path"].endswith(disposable.name)
    )
    assert matching["references"] == ["docs/protected-artifacts.json"]


def test_incomplete_and_possibly_active_runs_are_protected(
    tmp_path, historical_run, monkeypatch
):
    run, _, disposable, *_ = historical_run
    plan = artifacts.cleanup_plan(tmp_path)

    def active_process():
        raise ValueError("A training process may be active")

    monkeypatch.setattr(artifacts, "_assert_no_training_process", active_process)
    with pytest.raises(ValueError, match="process may be active"):
        artifacts.apply_cleanup(tmp_path, plan, plan["plan_id"])
    (run / "active.pid").write_text("123", encoding="utf-8")
    _age(run)
    assert artifacts.cleanup_plan(tmp_path)["remove"] == []
    assert disposable.is_dir()

    (run / "active.pid").unlink()
    (run / "summary.json").unlink()
    assert artifacts.cleanup_plan(tmp_path)["remove"] == []
    assert disposable.is_dir()


def test_verification_duplicates_use_content_and_respect_manifest(tmp_path):
    milestone = tmp_path / artifacts.TRAINING / "milestone7"
    canonical = milestone / "demonstrations" / "decisions.npz"
    copy = milestone / "demonstrations-verification" / "decisions.npz"
    for path, data in [(canonical, b"example-a"), (copy, b"example-b")]:
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    _age(milestone)
    assert artifacts.cleanup_plan(tmp_path)["remove"] == []

    copy.write_bytes(canonical.read_bytes())
    _age(milestone)
    plan = artifacts.cleanup_plan(tmp_path)
    assert plan["remove"][0]["duplicate"]["bytes"] == len(b"example-a")

    reference = copy.parent / "manifest.json"
    _json(reference, {"archive": copy.relative_to(tmp_path).as_posix()})
    _age(milestone)
    plan = artifacts.cleanup_plan(tmp_path)
    assert plan["remove"] == []
    assert len(plan["protected"][0]["duplicate"]["sha256"]) == 64
    assert plan["protected"][0]["references"] == [
        reference.relative_to(tmp_path).as_posix()
    ]


def test_outside_and_linked_paths_are_ineligible(tmp_path):
    repository = tmp_path / "repo"
    repository.mkdir()
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "sentinel").write_bytes(b"untouchable")
    with pytest.raises(ValueError, match="Invalid repository-relative path"):
        artifacts._path(repository, "../external")
    with pytest.raises(ValueError, match="Invalid repository-relative path"):
        artifacts._path(repository, "D:/external")
    link = repository / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                (
                    "$ErrorActionPreference='Stop'; New-Item -ItemType Junction "
                    "-Path $env:FORMULARL_TEST_LINK -Target $env:FORMULARL_TEST_TARGET"
                ),
            ],
            env={
                **os.environ,
                "FORMULARL_TEST_LINK": str(link),
                "FORMULARL_TEST_TARGET": str(outside),
            },
            check=True,
            capture_output=True,
            timeout=10,
        )
    assert artifacts.storage_audit(repository)["skipped_links"] == ["linked"]
    with pytest.raises(ValueError, match="linked or reparse path"):
        artifacts._path(repository, "linked/sentinel")
