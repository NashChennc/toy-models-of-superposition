from __future__ import annotations

import argparse
from pathlib import Path

from tms_repro.io import save_json

from . import adversarial, computation, geometry_variants, learning_dynamics, privileged_basis


def run(output_dir: str | Path, quick: bool = False, progress: bool = True) -> dict:
    output_dir = Path(output_dir)
    results = {
        "geometry_variants": geometry_variants.run(
            output_dir,
            quick=quick,
            seed=3,
            progress=progress,
        ),
        "learning_dynamics": learning_dynamics.run(
            output_dir,
            quick=quick,
            seed=4,
            progress=progress,
        ),
        "adversarial": adversarial.run(output_dir, quick=quick, seed=5, progress=progress),
        "privileged_basis": privileged_basis.run(
            output_dir,
            quick=quick,
            seed=6,
            progress=progress,
        ),
        "computation": computation.run(output_dir, quick=quick, seed=7, progress=progress),
    }
    save_json(results, output_dir / "remaining_metrics.json")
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
