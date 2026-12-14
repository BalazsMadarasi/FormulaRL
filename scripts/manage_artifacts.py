"""Audit local artifacts and apply explicitly confirmed, whole-bundle cleanup plans."""

import argparse
import codecs
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

TRAINING = "outputs/training"
REPORTS = f"{TRAINING}/milestone8/artifact-management"
HISTORICAL_RUNS = ("sac-circle", "sac-smoke", "sac-smoke-resumed")
VERIFICATION_RUNS = ("milestone7", "milestone8")
CHECKPOINT = re.compile(r"(periodic|best|final)-(\d{12})\Z")
REFERENCE = re.compile(
    r"(?<![\w.-])(?:(?:periodic|best|final)-\d{12}|demonstrations-verification)(?![\w.-])"
    r"|(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])"
)
RECORD_SUFFIXES = {
    ".md",
    ".rst",
    ".json",
    ".jsonl",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
    ".sha256",
    ".py",
    ".log",
}
RECORD_WORDS = (
    "audit",
    "checksum",
    "inventory",
    "manifest",
    "provenance",
    "protected",
    "report",
)
QUIET_SECONDS = 900
REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _io_path(path: Path) -> Path:
    if os.name != "nt" or str(path).startswith("\\\\?\\"):
        return path
    if str(path).startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + str(path)[2:])
    return Path("\\\\?\\" + str(path))


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & REPARSE_POINT
    )


def _checked(path: Path) -> Path:
    """Check all ancestors, including a Windows mount point or junction."""
    for part in (*reversed(path.parents), path):
        if _linked(_io_path(part).lstat()):
            raise ValueError(f"Refusing a linked or reparse path: {part}")
    return path


def _path(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if (
        not parts.parts
        or parts.is_absolute()
        or any(
            part == ".." or re.search(r'[\\:<>|?*"]|[ .]$', part)
            for part in parts.parts
        )
    ):
        raise ValueError(f"Invalid repository-relative path: {relative}")
    return _checked(root.joinpath(*parts.parts))


def _walk(directory: Path, *, skip: frozenset[Path] = frozenset()):
    """Yield paths and their lstat results, without following reparse points."""
    with os.scandir(_io_path(directory)) as entries:
        children = [
            (directory / entry.name, entry.stat(follow_symlinks=False))
            for entry in entries
            if directory / entry.name not in skip
        ]
    for path, info in sorted(children):
        yield path, info
        if not _linked(info) and stat.S_ISDIR(info.st_mode):
            yield from _walk(path, skip=skip)


def _bytes(info: os.stat_result) -> int:
    return info.st_size if stat.S_ISREG(info.st_mode) and not _linked(info) else 0


def storage_audit(root: Path) -> dict:
    root = _checked(root.absolute())
    sizes: dict[str, int] = {}
    generated_sizes: dict[str, int] = {}
    skipped_links = []
    files = 0
    for path, info in _walk(root):
        parts = path.relative_to(root).parts
        if _linked(info):
            skipped_links.append("/".join(parts))
        if not stat.S_ISREG(info.st_mode) or _linked(info):
            continue
        files += 1
        category = (
            parts[0] if parts[0] in {".venv", "cache", "outputs", ".git"} else "other"
        )
        size = _bytes(info)
        sizes[category] = sizes.get(category, 0) + size
        if parts[:1] == ("outputs",):
            group = (
                "/".join(parts[:3])
                if parts[:2] == ("outputs", "training")
                else "/".join(parts[:2])
            )
            generated_sizes[group] = generated_sizes.get(group, 0) + size
    return {
        "audited_utc": datetime.now(UTC).isoformat(),
        "root": str(root),
        "total_bytes": sum(sizes.values()),
        "files": files,
        "bytes_by_category": sizes,
        "largest_generated_groups": dict(
            sorted(generated_sizes.items(), key=lambda item: (-item[1], item[0]))[:25]
        ),
        "skipped_links": skipped_links,
    }


def _digest(path: Path) -> str:
    with _io_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _snapshot(path: Path) -> dict:
    before = _io_path(path).lstat()
    if _linked(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"Refusing a linked or nonregular artifact: {path}")
    digest = _digest(path)
    after = _io_path(path).lstat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"Artifact changed while being read: {path}")
    return {
        "name": path.name,
        "bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "inode": before.st_ino,
        "sha256": digest,
    }


def _read(path: Path) -> dict:
    value = json.loads(_io_path(_checked(path)).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _checkpoint_files(directory: Path) -> list[Path]:
    match = CHECKPOINT.fullmatch(directory.name)
    if match is None:
        raise ValueError(f"Unrecognized checkpoint name: {directory.name}")
    manifest = _read(directory / "manifest.json")
    config = manifest["config"]
    if (
        manifest["schema_version"] != 1
        or manifest["kind"] != match[1]
        or manifest["timesteps"] != int(match[2])
        or config["algorithm"] != "sac"
    ):
        raise ValueError(f"Unrecognized SAC checkpoint metadata: {directory.name}")
    expected = {"model.zip"}
    if config["normalize_observations"] or config["normalize_rewards"]:
        expected.add("normalization.pkl")
    if config["sac"]["save_replay_buffer"]:
        expected.add("replay_buffer.pkl")
    listed = manifest["files"]
    if set(listed) != expected or {p.name for p in directory.iterdir()} != expected | {
        "manifest.json"
    }:
        raise ValueError(
            f"Incomplete or unexpected checkpoint bundle: {directory.name}"
        )
    for name in expected:
        info = _checked(directory / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != listed[name]:
            raise ValueError(f"Unexpected checkpoint file or size: {directory / name}")
    return sorted(directory.iterdir())


def _completed_run(run: Path, now: float) -> set[str]:
    summary = _read(run / "summary.json")
    selection = _read(run / "best_checkpoint.json")
    final = summary["final_checkpoint"]
    best = summary["best_checkpoint"]
    if (
        final != f"checkpoints/final-{summary['timesteps']:012d}"
        or summary["timesteps"] < summary["target_timesteps"]
        or best != selection["checkpoint"]
    ):
        raise ValueError("Missing or inconsistent final and best checkpoint references")
    for name in {final, best}:
        if not re.fullmatch(r"checkpoints/(periodic|best|final)-\d{12}", name):
            raise ValueError("Unexpected best or final checkpoint location")
        _checkpoint_files(_path(run, name))
    for path, info in _walk(run):
        if (
            _linked(info)
            or info.st_mtime > now - QUIET_SECONDS
            or path.suffix.casefold() in {".tmp", ".lock", ".pid"}
            or path.name.casefold() in {"active", "heartbeat", "running"}
            or (path.parent.name == "checkpoints" and path.name.startswith("."))
        ):
            raise ValueError(f"Training run may be active: {path.relative_to(run)}")
    return {final.split("/")[1], best.split("/")[1]}


def _reference_files(root: Path):
    skip = frozenset({root / REPORTS, root / "outputs/spa_viewer/tools"})
    for directory in ("docs", "configs", "scripts", "formularl", "outputs", "cache"):
        try:
            path = _path(root, directory)
        except FileNotFoundError:
            continue
        for record, info in _walk(path, skip=skip):
            relative = record.relative_to(root).as_posix()
            if (
                _linked(info)
                or not stat.S_ISREG(info.st_mode)
                or relative == "scripts/manage_artifacts.py"
            ):
                continue
            suffix = record.suffix.casefold()
            name = record.name.casefold()
            if suffix in RECORD_SUFFIXES or (
                suffix in {".csv", ".tsv", ".html", ".jsonc"}
                and any(word in name for word in RECORD_WORDS)
            ):
                yield record
    for record in sorted(root.iterdir()):
        if (
            record.suffix in RECORD_SUFFIXES
            and stat.S_ISREG(record.lstat().st_mode)
            and not _linked(record.lstat())
        ):
            yield record


def _references(root: Path, items: list[dict]) -> None:
    lookup: dict[str, list[dict]] = {}
    for item in items:
        # A bare checkpoint name may be an unqualified reference in a report.
        # Retaining same-numbered checkpoints across the short allowlist is safe.
        keys = {
            PurePosixPath(item["path"]).name.casefold(),
            *(file["sha256"] for file in item["files"]),
        }
        for key in keys:
            lookup.setdefault(key, []).append(item)
    if not lookup:
        return
    for record in _reference_files(root):
        relative = record.relative_to(root).as_posix()
        contents = _io_path(_checked(record)).read_bytes()
        encoding = "utf-8-sig"
        if contents.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            encoding = "utf-16"
        data = contents.decode(encoding, errors="replace").casefold()
        for key in {match.group() for match in REFERENCE.finditer(data)}:
            for item in lookup.get(key, ()):
                if relative not in item["references"]:
                    item["references"].append(relative)


def _new_item(root: Path, path: Path) -> dict:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": 0,
        "files": [],
        "reasons": [],
        "references": [],
    }


def _checkpoint_items(root: Path, now: float):
    for name in HISTORICAL_RUNS:
        try:
            run = _path(root, f"{TRAINING}/{name}")
            checkpoints = _checked(run / "checkpoints")
        except FileNotFoundError:
            continue
        retained = set()
        problem = None
        try:
            retained = _completed_run(run, now)
        except (OSError, ValueError, KeyError, TypeError) as error:
            problem = f"Run completion or inactivity could not be established ({error})"
        for path in sorted(checkpoints.iterdir()):
            item = _new_item(root, path)
            try:
                _checked(path)
                files = _checkpoint_files(path)
                item["bytes"] = sum(_bytes(file.lstat()) for file in files)
                if problem:
                    item["reasons"].append(problem)
                if path.name in retained or not path.name.startswith("periodic-"):
                    item["reasons"].append("Best or final checkpoint")
                if path.name == "periodic-000000000000":
                    item["reasons"].append("Initialization checkpoint")
                if (path / "normalization.pkl").exists():
                    item["reasons"].append("Includes protected normalization state")
                if not item["reasons"]:
                    item["files"] = [_snapshot(file) for file in files]
            except (OSError, ValueError, KeyError, TypeError) as error:
                item["reasons"].append(str(error))
            yield item


def _verification_items(root: Path, now: float):
    for name in VERIFICATION_RUNS:
        base = f"{TRAINING}/{name}"
        try:
            directory = _path(root, f"{base}/demonstrations-verification")
        except FileNotFoundError:
            continue
        item = _new_item(root, directory)
        try:
            candidate = _checked(directory / "decisions.npz")
            original = _path(root, f"{base}/demonstrations/decisions.npz")
            copy = _snapshot(candidate)
            canonical = _snapshot(original)
            contents = list(_walk(directory))
            item["bytes"] = sum(_bytes(info) for _, info in contents)
            if copy["sha256"] == canonical["sha256"]:
                item["duplicate"] = {
                    "candidate": candidate.relative_to(root).as_posix(),
                    "retained": original.relative_to(root).as_posix(),
                    "sha256": canonical["sha256"],
                    "bytes": canonical["bytes"],
                }
            else:
                item["reasons"].append(
                    "Verification archive differs from the retained archive"
                )
            if len(contents) != 1:
                item["reasons"].append(
                    "Verification provenance or additional files are present"
                )
            if (
                directory.stat().st_mtime > now - QUIET_SECONDS
                or candidate.stat().st_mtime > now - QUIET_SECONDS
            ):
                item["reasons"].append("Verification directory was recently modified")
            if not item["reasons"]:
                item["files"] = [copy]
                item["retained_file"] = canonical
        except (OSError, ValueError) as error:
            item["reasons"].append(str(error))
        yield item


def _plan_id(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cleanup_plan(root: Path, *, now: float | None = None) -> dict:
    root = _checked(root.absolute())
    now = time.time() if now is None else now
    items = [*_checkpoint_items(root, now), *_verification_items(root, now)]
    _references(root, items)
    eligible = []
    protected = []
    for item in items:
        if item["references"]:
            item["reasons"].append(
                "Referenced by retained reports, manifests or source"
            )
        if item["reasons"]:
            item.pop("files")
            item.pop("retained_file", None)
            protected.append(item)
        else:
            eligible.append(item)
    plan = {
        "schema_version": 1,
        "root": str(root),
        "remove": eligible,
        "protected": protected,
        "files_to_remove": sum(len(item["files"]) for item in eligible),
        "bytes_to_remove": sum(item["bytes"] for item in eligible),
        "protected_candidate_bytes": sum(item["bytes"] for item in protected),
        "archival": (
            "For space recovery, consider lossless copies of whole protected historical "
            "run directories with their relative paths, manifests, checkpoint bundles "
            "and TensorBoard logs. Verify the archive and restore by hashes before "
            "considering any change to the original paths."
        ),
    }
    return {**plan, "plan_id": _plan_id(plan)}


def _assert_no_training_process() -> None:
    if os.name == "nt":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            (
                "$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process | "
                "Where-Object { $_.Name -match 'python|pypy' } | "
                "ForEach-Object { if ($_.CommandLine) { $_.CommandLine } else { 'unknown-python-process' } }"
            ),
        ]
    else:
        command = ["ps", "-eo", "args="]
    try:
        processes = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            check=True,
        ).stdout
    except subprocess.CalledProcessError:
        if os.name != "nt":
            raise
        _assert_no_other_python()
        return
    if re.search(
        r"train[_-](?:agent|imitation)\b|generate_demonstrations\b|unknown-python-process"
        r"|(?:sac-circle|sac-smoke(?:-resumed)?)[\\/]",
        processes,
        re.IGNORECASE,
    ):
        raise ValueError("A training or data collection process may be active")


def _assert_no_other_python() -> None:
    """Fall back to PID checks when Windows restricts WMI commands."""
    process_list = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            (
                "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                "ConvertTo-Json -InputObject @(Get-Process | "
                "Where-Object { $_.ProcessName -match '^(python|pypy|py$)' } | "
                "Select-Object Id,Path)"
            ),
        ],
        capture_output=True,
        encoding="utf-8-sig",
        timeout=15,
        check=True,
    )
    processes = json.loads(process_list.stdout or "[]")
    for process in processes:
        pid = process["Id"]
        if pid == os.getpid():
            continue
        if (
            pid == os.getppid()
            and sys.prefix != sys.base_prefix
            and process["Path"]
            and Path(process["Path"]) == Path(sys.executable)
        ):
            continue
        raise ValueError(f"An unclassified Python process may be active (PID {pid}).")


def _record_directory(root: Path) -> Path:
    path = root
    for part in PurePosixPath(REPORTS).parts:
        path /= part
        path.mkdir(exist_ok=True)
        _checked(path)
    return path


def _write_once(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def _publish_report(path: Path, data: dict) -> None:
    try:
        _write_once(path, data)
    except FileExistsError:
        if _read(path) != data:
            raise


def apply_cleanup(root: Path, plan: dict, confirmation: str) -> dict:
    root = _checked(root.absolute())
    if not confirmation or confirmation != plan.get("plan_id"):
        raise ValueError("Confirmation must match this plan's exact ID")
    fingerprint = _plan_id(
        {key: value for key, value in plan.items() if key != "plan_id"}
    )
    current = cleanup_plan(root)
    if fingerprint != confirmation or any(
        plan.get(key) != current[key] for key in ("schema_version", "root", "remove")
    ):
        raise ValueError(
            "Cleanup plan is stale or modified. Generate and review a new plan."
        )
    if not plan["remove"]:
        return {"plan_id": confirmation, "deleted_files": 0, "deleted_bytes": 0}
    _assert_no_training_process()
    record_dir = _record_directory(root) / confirmation
    record_dir.mkdir()
    _write_once(record_dir / "approved-plan.json", plan)
    deleted = []
    try:
        for position, item in enumerate(plan["remove"]):
            source = _path(root, item["path"])
            files = item["files"]
            if [_snapshot(file) for file in sorted(source.iterdir())] != files:
                raise ValueError(f"Bundle changed before staging: {source}")
            if "retained_file" in item:
                retained = _path(root, item["duplicate"]["retained"])
                if _snapshot(retained) != item["retained_file"]:
                    raise ValueError(f"Retained verification copy changed: {retained}")
            staged = record_dir / f"bundle-{position:03d}"
            source.rename(staged)
            try:
                if [_snapshot(file) for file in sorted(staged.iterdir())] != files:
                    raise ValueError(f"Bundle changed during staging: {staged}")
            except (OSError, ValueError):
                if not os.path.lexists(source):
                    _checked(staged).rename(_checked(source.parent) / source.name)
                raise
            for file in files:
                _checked(staged / file["name"]).unlink()
                deleted.append(
                    {"path": f"{item['path']}/{file['name']}", "bytes": file["bytes"]}
                )
            staged.rmdir()
    except Exception as error:
        _write_once(
            record_dir / "result.json", {"deleted": deleted, "error": str(error)}
        )
        raise
    result = {
        "plan_id": confirmation,
        "deleted_files": len(deleted),
        "deleted_bytes": sum(file["bytes"] for file in deleted),
        "deleted": deleted,
    }
    _write_once(record_dir / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "The default is a read-only dry run. Eligibility is limited to older "
            "whole SAC checkpoint bundles and exact duplicate verification archives "
            "in explicitly supported directories."
        ),
    )
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).absolute().parents[1]
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--audit", action="store_true", help="Report repository disk usage."
    )
    modes.add_argument(
        "--write-audit", action="store_true", help="Save a read-only audit."
    )
    modes.add_argument("--write-plan", action="store_true", help="Save a dry-run plan.")
    modes.add_argument(
        "--apply-plan", type=Path, help="Apply a previously reviewed plan."
    )
    parser.add_argument("--confirm", help="Exact ID from the reviewed plan.")
    args = parser.parse_args()
    try:
        root = _checked(args.repo.absolute())
        if args.apply_plan:
            if not args.confirm:
                parser.error("--apply-plan requires --confirm PLAN_ID")
            result = apply_cleanup(
                root, _read(args.apply_plan.absolute()), args.confirm
            )
        elif args.audit or args.write_audit:
            result = storage_audit(root)
            if args.write_audit:
                path = (
                    _record_directory(root) / f"storage-audit-{_plan_id(result)}.json"
                )
                _publish_report(path, result)
                result = {"audit_path": str(path), **result}
        else:
            result = cleanup_plan(root)
            if args.write_plan:
                path = (
                    _record_directory(root) / f"cleanup-plan-{result['plan_id']}.json"
                )
                _publish_report(path, result)
                result = {"plan_path": str(path), **result}
        print(json.dumps(result, indent=2))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
