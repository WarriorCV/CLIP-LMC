"""Run the Oxford main experiment with pretrained weights or train from scratch."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-one", action="store_true", help="train from scratch with seed 11")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "3"

    import torch
    from clip_lmc.config import Config
    from clip_lmc.engine import run

    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mode = "train" if args.one else "pretrained"
    out = Path("runs") / f"{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    print(f"Oxford | {mode} | {device} | seed {cfg.seed}", flush=True)
    run(cfg, out, device, train=args.one)

    from clip_lmc.evaluation import score

    scores = score(out)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    for row in scores:
        print(f"{row['view']}  ACC {row['ACC']:.3%}  NMI {row['NMI']:.3%}  ARI {row['ARI']:.3%}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
