from __future__ import annotations

import argparse
from pathlib import Path

from tms_repro.io import save_json

from . import demonstrating_superposition, geometry, phase_change


def run(output_dir: str | Path, quick: bool = False, progress: bool = True) -> dict:
    output_dir = Path(output_dir)
    results = {
        "demonstrating_superposition": demonstrating_superposition.run(
            output_dir, quick=quick, seed=0, progress=progress
        ),
        "phase_change": phase_change.run(
            output_dir, quick=quick, case="both", seed=1, progress=progress
        ),
        "geometry": geometry.run(output_dir, quick=quick, seed=2, progress=progress),
    }
    save_json(results, output_dir / "core_metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, progress=not args.no_progress)


if __name__ == "__main__":
    main()
