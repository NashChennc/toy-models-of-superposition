from __future__ import annotations

import argparse
import time
from pathlib import Path

from tms_repro.io import config_hash, ensure_dir, load_json, save_json

from .registry import EXPERIMENTS, selected_experiments


def _outputs_exist(output_dir: Path, outputs: tuple[str, ...]) -> bool:
    return all((output_dir / output).exists() and (output_dir / output).stat().st_size > 0 for output in outputs)


def run(
    output_dir: str | Path,
    quick: bool = False,
    only: str | None = None,
    resume: bool = False,
    progress: bool = True,
) -> dict:
    output_dir = ensure_dir(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = load_json(manifest_path, default={"experiments": {}})
    manifest.setdefault("experiments", {})

    results = {}
    for spec in selected_experiments(only):
        cfg = spec.config(quick=quick)
        cfg_hash = config_hash(cfg)
        previous = manifest["experiments"].get(spec.experiment_id, {})
        if (
            resume
            and previous.get("status") == "completed"
            and previous.get("config_hash") == cfg_hash
            and _outputs_exist(output_dir, spec.outputs)
        ):
            results[spec.experiment_id] = {
                "status": "skipped",
                "reason": "completed",
                "config_hash": cfg_hash,
            }
            continue

        start = time.time()
        manifest["experiments"][spec.experiment_id] = {
            "status": "running",
            "config_hash": cfg_hash,
            "title": spec.title,
            "section": spec.section,
            "quick": quick,
            "started_at": start,
        }
        save_json(manifest, manifest_path)

        result = spec.runner(output_dir, quick=quick, progress=progress)
        elapsed = time.time() - start
        missing = [output for output in spec.outputs if not (output_dir / output).exists()]
        status = "completed" if not missing else "partial"
        entry = {
            "status": status,
            "config_hash": cfg_hash,
            "title": spec.title,
            "section": spec.section,
            "quick": quick,
            "elapsed_seconds": elapsed,
            "outputs": list(spec.outputs),
            "missing_outputs": missing,
        }
        manifest["experiments"][spec.experiment_id] = entry
        save_json(manifest, manifest_path)
        results[spec.experiment_id] = {"manifest": entry, "result": result}

    save_json(results, output_dir / "run_all_metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--paper-size", action="store_true")
    parser.add_argument("--only", default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(
        args.output_dir,
        quick=args.quick or not args.paper_size,
        only=args.only,
        resume=args.resume,
        progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
