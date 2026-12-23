"""CLI for the synthetic platform.

Two commands:

    python -m generator.run history
        Write the pre-experiment history slice handed to the analyst:
        ``data/history/raw/{events,users,traffic_quality}.parquet``.

    python -m generator.run experiment --design experiment.json
        Launch the experiment according to the analyst's design and seal the
        ground truth hashes in ``docs/SEALED.md``.

The hidden world parameters never enter manifests or public docs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path

from .config import WorldParams
from .design import load_design
from .simulate import simulate_history, simulate_world

SEAL_BEGIN = "<!-- SEALED:BEGIN -->"
SEAL_END = "<!-- SEALED:END -->"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_seal_doc(
    path: Path,
    *,
    design: dict,
    seed: int,
    hashes: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    block = "\n".join(
        [
            SEAL_BEGIN,
            f"Главный мир: `make experiment` по `experiment.json` (seed `{seed}`).",
            "",
            f"Дизайн: `n_users={design['n_users']}`, `t0={design['t0']}`, "
            f"`history_days={design['history_days']}`, "
            f"`enroll_days={design['enroll_days']}`, "
            f"`treatment_share={design['treatment_share']}`, "
            f"`assignment_rule={design['assignment_rule']}`, "
            f"`eligible_threshold_rub={design['eligible_threshold_rub']}`, "
            f"`mde_pp={design['mde_pp']}`, "
            f"`primary_window_hours={design['primary_window_hours']}`, "
            f"`guardrail_window_days={design['guardrail_window_days']}`, "
            f"`audience_platforms={design['audience_platforms']}`.",
            "",
            "| Файл | sha256 |",
            "|---|---|",
            f"| `ground_truth/users.parquet` | `{hashes['users.parquet']}` |",
            f"| `ground_truth/ate.json` | `{hashes['ate.json']}` |",
            SEAL_END,
        ]
    )
    if SEAL_BEGIN in text and SEAL_END in text:
        before = text.split(SEAL_BEGIN)[0]
        after = text.split(SEAL_END, 1)[1]
        path.write_text(before + block + after, encoding="utf-8")
    else:
        path.write_text(text.rstrip() + "\n\n" + block + "\n", encoding="utf-8")


def _history(args: argparse.Namespace) -> None:
    params = WorldParams()
    if args.seed is not None:
        params = replace(params, seed=args.seed)

    started = time.time()
    history = simulate_history(
        params,
        n_users=args.users,
        t0=args.t0,
        history_days=args.days,
    )

    raw = Path(args.data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    history.events.to_parquet(raw / "events.parquet", index=False)
    history.users.to_parquet(raw / "users.parquet", index=False)
    history.traffic_quality.to_parquet(raw / "traffic_quality.parquet", index=False)

    counts = history.events["event_type"].value_counts().sort_index().to_dict()
    end = date.fromisoformat(args.t0)
    start = end - timedelta(days=args.days)
    manifest = {
        "kind": "history",
        "seed": params.seed,
        "n_users": args.users,
        "t0": args.t0,
        "history_days": args.days,
        "period": {"start": start.isoformat(), "end": args.t0},
        "n_events": int(len(history.events)),
        "event_counts": {k: int(v) for k, v in counts.items()},
    }
    (Path(args.data_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )

    print(f"history: {args.days} days, users: {args.users}, seed: {params.seed}")
    print(f"events: {len(history.events):,} {counts}")
    print(f"wrote: {raw}")
    print(f"done in {time.time() - started:.1f}s")


def _experiment(args: argparse.Namespace) -> None:
    design = load_design(args.design)
    params = WorldParams()
    if args.seed is not None:
        params = replace(params, seed=args.seed)

    started = time.time()
    world = simulate_world(params, design)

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
    hashes = {
        truth_path.name: sha256_file(truth_path),
        ate_path.name: sha256_file(ate_path),
    }
    design_dict = design.to_dict()
    manifest = {
        "kind": "experiment",
        "seed": params.seed,
        "design": design_dict,
        "n_events": int(len(world.events)),
        "event_counts": {k: int(v) for k, v in counts.items()},
        "n_assigned": int(len(world.assignment)),
        "truth_sha256": hashes,
    }
    (Path(args.data_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    if args.seal_doc:
        _write_seal_doc(
            Path(args.seal_doc),
            design=design_dict,
            seed=params.seed,
            hashes=hashes,
        )

    print(f"experiment: users: {design.n_users}, seed: {params.seed}")
    print(f"design: {asdict(design)}")
    print(f"events: {len(world.events):,} {counts}")
    print(f"assigned: {len(world.assignment):,}")
    print(f"wrote: {raw}")
    print(f"sealed: {truth}")
    for name, digest in hashes.items():
        print(f"  {name}: {digest}")
    if args.seal_doc:
        print(f"updated: {args.seal_doc}")
    print(f"done in {time.time() - started:.1f}s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_hist = sub.add_parser("history", help="write pre-experiment history slice")
    p_hist.add_argument("--users", type=int, default=200_000)
    p_hist.add_argument("--days", type=int, default=30)
    p_hist.add_argument("--t0", default="2026-01-12")
    p_hist.add_argument("--seed", type=int, default=None)
    p_hist.add_argument("--data-dir", default="data/history")
    p_hist.set_defaults(func=_history)

    p_exp = sub.add_parser("experiment", help="run the experiment from an analyst design")
    p_exp.add_argument("--design", required=True, help="path to experiment.json")
    p_exp.add_argument("--seed", type=int, default=None)
    p_exp.add_argument("--data-dir", default="data")
    p_exp.add_argument("--truth-dir", default="ground_truth")
    p_exp.add_argument("--seal-doc", default="docs/SEALED.md")
    p_exp.set_defaults(func=_experiment)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
