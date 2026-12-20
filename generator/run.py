"""CLI: generate one simulated world and seal its ground truth.

Usage:
    uv run python -m generator.run
    uv run python -m generator.run --users 20000 --seed 7 --data-dir data_test --truth-dir data_test/ground_truth
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import Params
from .simulate import simulate_world


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=None, help="override n_users")
    parser.add_argument("--seed", type=int, default=None, help="override seed")
    parser.add_argument("--data-dir", default="data", help="raw tables directory")
    parser.add_argument("--truth-dir", default="ground_truth", help="sealed truth directory")
    args = parser.parse_args(argv)

    params = Params()
    if args.users is not None:
        params = replace(params, n_users=args.users)
    if args.seed is not None:
        params = replace(params, seed=args.seed)

    started = time.time()
    world = simulate_world(params)

    raw = Path(args.data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    world.events.to_parquet(raw / "events.parquet", index=False)
    world.users.to_parquet(raw / "users.parquet", index=False)
    world.assignment.to_parquet(raw / "assignment.parquet", index=False)
    world.traffic_quality.to_parquet(raw / "traffic_quality.parquet", index=False)

    truth = Path(args.truth_dir)
    truth.mkdir(parents=True, exist_ok=True)
    truth_path = truth / "users.parquet"
    ate_path = truth / "ate.json"
    world.ground_truth.to_parquet(truth_path, index=False)
    ate_path.write_text(json.dumps(world.ate, ensure_ascii=False, indent=2) + "\n")

    counts = world.events["event_type"].value_counts().sort_index().to_dict()
    hashes = {truth_path.name: sha256_file(truth_path), ate_path.name: sha256_file(ate_path)}

    manifest = {
        "params": asdict(params),
        "n_events": int(len(world.events)),
        "event_counts": {k: int(v) for k, v in counts.items()},
        "n_assigned": int(len(world.assignment)),
        "truth_sha256": hashes,
    }
    (Path(args.data_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )

    print(f"users: {params.n_users}, seed: {params.seed}")
    print(f"events: {len(world.events):,} {counts}")
    print(f"assigned: {len(world.assignment):,}")
    print(f"wrote: {raw}")
    print(f"sealed: {truth}")
    for name, digest in hashes.items():
        print(f"  {name}: {digest}")
    print(f"done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
