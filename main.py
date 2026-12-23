"""Oxford training, checkpoint inference and post-hoc scoring."""

import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--weights", type=Path, help="evaluate a directory containing V2.pt and V3.pt")
    mode.add_argument("--initial", type=Path, help="verify and load the initial.pt for this seed")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--loss", choices=("R", "RP", "RS", "RPS"), default="RPS")
    p.add_argument("--device", choices=("cuda", "cpu"))
    p.add_argument("--out", type=Path, help="new output directory")
    args = p.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "3"

    import torch
    from clip_lmc.config import Config
    from clip_lmc.engine import run

    cfg = Config(seed=args.seed, ablation=args.loss)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    mode_name = "eval" if args.weights else "train"
    out = args.out or Path("runs") / f"{mode_name}-{cfg.ablation}-s{cfg.seed}"
    if out.exists():
        p.error(f"{out} already exists. Select a new --out directory.")
    if args.weights and not all((args.weights / f"V{i}.pt").is_file() for i in (2, 3)):
        p.error("Both V2.pt and V3.pt are needed in --weights")
    if args.initial and not args.initial.is_file():
        p.error("The --initial file was not found")
    print(f"Oxford | {mode_name} | {device} | seed {cfg.seed} | {cfg.ablation}", flush=True)
    run(cfg, out, device, weights=args.weights, initial=args.initial)

    from clip_lmc.evaluation import score

    scores = score(out)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    for row in scores:
        print(f"{row['view']}  ACC {row['ACC']:.3%}  NMI {row['NMI']:.3%}  ARI {row['ARI']:.3%}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
