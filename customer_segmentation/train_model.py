"""Train the K-Means segmentation model headlessly and save artifacts for the app.

Usage:
    python train_model.py                       # uses data/Churn_Modelling.csv
    python train_model.py --data my.csv --k 5   # custom file / force k
"""
import argparse
from pathlib import Path

import pandas as pd

import config as cfg
import segmentation as seg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=cfg.DATA_PATH, help="CSV with churn data")
    ap.add_argument("--k", type=int, default=None, help="force the number of clusters")
    ap.add_argument("--out", type=Path, default=cfg.ARTIFACT_DIR, help="artifact folder")
    args = ap.parse_args()

    bundle, segmented = seg.run_training(pd.read_csv(args.data), k=args.k)
    seg.save_artifacts(bundle, segmented, args.out)

    rec = bundle["recommendation"]
    print(f"elbow k={rec['elbow_k']} | best silhouette k={rec['silhouette_k']} | "
          f"chosen k={bundle['k']} | silhouette={bundle['silhouette']:.3f}")
    show = bundle["profile"][["Customers", "Churn rate", "Risk tier"]].copy()
    show.insert(0, "Name", show.index.map(bundle["cluster_names"]))
    print(show.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved to {args.out}/")


if __name__ == "__main__":
    main()
