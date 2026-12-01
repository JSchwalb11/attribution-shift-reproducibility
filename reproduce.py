"""Recompute the clean results, check archived summaries, and render figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def check_manifest() -> int:
    manifest = ROOT / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError("The frozen release requires a SHA256SUMS manifest")
    names = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or name in names:
            raise ValueError(f"Invalid manifest entry: {name}")
        if sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        names.add(name)
    if not names:
        raise ValueError("Empty checksum manifest")
    return len(names)


def rows(name: str) -> list[dict[str, str]]:
    with (ROOT / "design" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_rows(name: str) -> list[dict[str, str]]:
    with (ROOT / "clean" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_design() -> dict[str, int]:
    photos = rows("photo-roster.csv")
    source = rows("source-provenance.csv")
    checkpoints = rows("checkpoints.csv")
    draws = rows("measurement-draws.csv")
    contracts = rows("metric-contracts.csv")
    assert len(photos) == len(source) == 50
    local = {row["image"]: row["jpeg_sha256"] for row in photos}
    assert local == {row["historical_id"]: row["local_sha256"] for row in source}
    classes = {row["class_name"] for row in photos}
    assert len(classes) == 10
    assert all(sum(row["class_name"] == group for row in photos) == 5 for group in classes)
    assert sum(row["official_split"] == "train" for row in source) == 48
    assert sum(row["official_split"] == "validation" for row in source) == 2
    assert len(checkpoints) == len({r["checkpoint"] for r in checkpoints}) == 7
    assert len(draws) == len({r["seed"] for r in draws}) == 42
    assert len(contracts) == len({(r["method"], r["metric"]) for r in contracts}) == 403
    assert len({r["method"] for r in contracts}) == 13
    assert len({r["metric"] for r in contracts}) == 31
    assert [(r["image"], r["class_name"]) for r in photos] == [
        (r["image"], r["class_name"]) for r in clean_rows("photos.csv")]
    manifest = clean_rows("manifest.csv")
    assert {(r["draw"], r["seed"]) for r in draws} == {
        (r["draw"], r["seed"]) for r in manifest}
    assert {r["checkpoint"] for r in checkpoints} == {r["model"] for r in manifest}
    provenance = json.loads((ROOT / "design" / "provenance.json").read_text())
    assert provenance["verified_shards"] == 588
    assert provenance["scheduled_observations_accounted_for"] == 2 * 50 * 7 * 42 * 13 * 31
    return {"photos": 50, "classes": 10, "checkpoints": 7, "draws": 42, "contracts": 403}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh directory outside the release for computed outputs")
    parser.add_argument("--points-only", action="store_true",
                        help="Skip clean tracking and revised localization intervals and frontier sensitivity")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        parser.error("--output must be outside the frozen input directory")
    if output.exists() and any(output.iterdir()):
        parser.error("--output must be empty or not exist")
    output.mkdir(parents=True, exist_ok=True)

    verified_files = check_manifest()
    design = check_design()
    print(f"Verified {verified_files} frozen files and the registered design")
    sections = {
        "clean": ["--out", str(output / "clean")] +
                 (["--points-only"] if args.points_only else ["--all-intervals"]),
        "paired": ["--output", str(output / "paired")],
        "supporting": ["--output", str(output / "supporting")],
    }
    for name, options in sections.items():
        (output / name).mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / name / "reproduce.py"), *options],
                       cwd=ROOT, check=True)
    completed = list(sections)
    if not args.points_only:
        subprocess.run([sys.executable, str(ROOT / "clean-localization" / "reproduce.py"),
                        "--repo", str(ROOT), "--output", str(output / "clean-localization")],
                       cwd=ROOT, check=True)
        completed.append("clean-localization")
        subprocess.run([sys.executable, str(ROOT / "sensitivity" / "reproduce.py"),
                        "--repository", str(ROOT), "--output", str(output / "sensitivity")],
                       cwd=ROOT, check=True)
        completed.append("sensitivity")
    subprocess.run([sys.executable, str(ROOT / "dedup" / "check_clean_dedup.py"),
                    "--repository", str(ROOT), "--output", str(output / "dedup")],
                   cwd=ROOT, check=True)
    completed.append("dedup")
    subprocess.run([sys.executable, str(ROOT / "timing" / "reproduce.py"),
                    "--output", str(output / "timing")], cwd=ROOT, check=True)
    completed.append("timing")
    subprocess.run([sys.executable, str(ROOT / "figures" / "reproduce.py"),
                    "--repository", str(ROOT), "--results", str(output),
                    "--output", str(output / "figures")], cwd=ROOT, check=True)
    report = {
        "verified_files": verified_files,
        "design": design,
        "clean_bootstrap_requested": not args.points_only,
        "scope": "Clean statistical analysis and sensitivity checks, pooled timing reaggregation, and supplied paired and supporting summary checks.",
        "sections_completed": [*completed, "figures"],
    }
    (output / "release-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"All requested reproducibility checks completed: {output}")


if __name__ == "__main__":
    main()
