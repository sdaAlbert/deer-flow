"""Recompute document-level retrieval metrics from a run's JSONL cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    cases_path = run_dir / "retrieval_cases.jsonl"
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "manifest.json"
    if not cases_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Expected retrieval_cases.jsonl and manifest.json in run directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Refusing to summarize an incomplete run")
    summary = evaluate._summarize_recorded_cases(cases_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["metric_unit"] = summary["metric_unit"]
    manifest["summary_recomputed_at"] = evaluate._utc_now()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
