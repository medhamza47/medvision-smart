"""Étape 1 du plan de travail : audit BUSI, détection de quasi-doublons et figeage des partitions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from medvision.data.busi import audit_busi_integrity, download_busi, scan_busi_dataset
from medvision.data.dedup import (
    build_stratified_group_split,
    compute_image_hashes,
    detect_near_duplicates,
    pairwise_hamming_matrix,
)
from medvision.data.preprocess import audit_resize_lesion_loss
from medvision.metrics.stats import assign_lesion_size_groups
from medvision.utils import ensure_dir, load_config, save_json
from medvision.visualization.plots import (
    plot_duplicate_contact_sheet,
    plot_resize_lesion_loss,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit BUSI, déduplication et figeage du split.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--phash-thresh", type=int, default=None)
    parser.add_argument("--dhash-thresh", type=int, default=None)
    parser.add_argument("--partition", type=Path, help="CSV des affectations figées à réutiliser.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(cfg["project"]["output_dir"])
    splits_dir = ensure_dir(out_dir / "splits")
    tables_dir = ensure_dir(out_dir / "tables")
    figs_dir = ensure_dir(out_dir / "figures")

    ph_thr = int(args.phash_thresh if args.phash_thresh is not None else cfg["data"]["phash_hamming_threshold"])
    dh_thr = int(args.dhash_thresh if args.dhash_thresh is not None else cfg["data"]["dhash_hamming_threshold"])

    print("[1/5] Téléchargement / localisation du dataset BUSI...")
    busi_root = download_busi(cfg["project"]["data_dir"])
    df = scan_busi_dataset(busi_root)
    integrity = audit_busi_integrity(df)
    print("Audit intégrité :", integrity)

    print("[2/5] Calcul des empreintes perceptuelles (pHash, dHash, SHA-256 16x16)...")
    df, ph_bits, dh_bits = compute_image_hashes(df, hash_size=int(cfg["data"]["hash_size"]))

    ph_mat = pairwise_hamming_matrix(ph_bits)
    dh_mat = pairwise_hamming_matrix(dh_bits)
    np.fill_diagonal(ph_mat, 999)
    np.fill_diagonal(dh_mat, 999)
    df["min_phash_dist"] = ph_mat.min(axis=1)
    df["min_dhash_dist"] = dh_mat.min(axis=1)

    print(f"[3/5] Regroupement des quasi-doublons (pHash <= {ph_thr} ou dHash <= {dh_thr})...")
    grouped_df, pairs, dup_summary = detect_near_duplicates(
        df,
        ph_bits,
        dh_bits,
        phash_threshold=ph_thr,
        dhash_threshold=dh_thr,
        require_both=False,
    )
    print("Résumé déduplication :", dup_summary)

    pairs_df = pd.DataFrame([vars(p) for p in pairs])
    pairs_df.to_csv(splits_dir / "near_duplicate_pairs.csv", index=False)
    plot_duplicate_contact_sheet(
        grouped_df, pairs, figs_dir / "quasi_duplicates_inspection.png", max_pairs=16
    )

    print("[4/5] Construction et figeage de la partition StratifiedGroupKFold...")
    if args.partition:
        reference = pd.read_csv(args.partition, usecols=["image_id", "fold", "split"])
        if set(reference["image_id"]) != set(grouped_df["image_id"]):
            raise ValueError("Les images BUSI diffèrent de la partition de référence.")
        split_df = grouped_df.merge(reference, on="image_id", validate="one_to_one")
        if set(split_df["split"]) != {"train", "val", "test"}:
            raise ValueError("La partition de référence doit contenir train, val et test.")
        folds = split_df.groupby("group_id")[["fold", "split"]].nunique()
        if folds.gt(1).any().any():
            raise ValueError("La partition de référence sépare un groupe de quasi-doublons.")
    else:
        split_df = build_stratified_group_split(
            grouped_df,
            n_splits=int(cfg["data"]["n_splits"]),
            val_fold=int(cfg["data"]["val_fold"]),
            test_fold=int(cfg["data"]["test_fold"]),
            random_state=int(cfg["data"]["split_seed"]),
        )
    split_df, (q1, q2) = assign_lesion_size_groups(split_df)

    split_csv = splits_dir / "busi_partitions.csv"
    split_df.to_csv(split_csv, index=False)

    # Tableau de synthèse des partitions
    part_tab = pd.crosstab(split_df["split"], split_df["category"], margins=True)
    part_tab.to_csv(tables_dir / "partitions_summary.csv")
    print("\nRépartition des ensembles :")
    print(part_tab)

    print("[5/5] Quantification de la perte de lésions au redimensionnement (96..512)...")
    resize_audit = audit_resize_lesion_loss(split_df, resolutions=cfg["data"]["resolutions"])
    resize_audit.to_csv(tables_dir / "resize_lesion_audit.csv", index=False)
    plot_resize_lesion_loss(resize_audit, figs_dir / "resize_lesion_loss.png")
    print(resize_audit.to_string(index=False))

    save_json(
        {
            "integrity": integrity,
            "deduplication": dup_summary,
            "size_terciles_train_ratio": {"q1": q1, "q2": q2},
            "split_counts": {
                s: {k: int(v) for k, v in split_df[split_df["split"] == s]["category"].value_counts().to_dict().items()}
                for s in ("train", "val", "test")
            },
        },
        splits_dir / "split_summary.json",
    )
    print(f"\nTerminé. Partition figée dans {split_csv}")


if __name__ == "__main__":
    main()
