"""Orchestrateur expérimental complet (Étapes 1 à 5 de la fiche de remarques)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from medvision.data.busi import load_image_rgb, load_merged_mask
from medvision.losses.losses import build_loss
from medvision.metrics.image_level import evaluate_predictions_dataframe
from medvision.metrics.stats import (
    aggregate_multiseed_summaries,
    bootstrap_ci_metric,
    compute_binary_calibration_metrics,
    paired_bootstrap_dice_diff,
)
from medvision.models.classic import OtsuBaseline, RandomForestBaseline
from medvision.models.pretrained import PretrainedUNetFamily
from medvision.models.unet import SimpleCNN, UNet, UNetPlusPlus
from medvision.models.yolo_seg import run_yolo_seg_experiment
from medvision.training.postprocess import (
    apply_postprocessing,
    apply_soft_cls_modulation,
    compare_at_comparable_sensitivity,
    sweep_postprocessing_on_validation,
)
from medvision.training.trainer import _build_gt_cache, train_segmentation_model
from medvision.utils import (
    count_parameters,
    ensure_dir,
    get_device,
    load_config,
    measure_inference_latency,
    save_json,
    set_seed,
)


def _save_records_npz(records: list[dict[str, Any]], out_npz: Path) -> None:
    """Sauvegarde compacte des prédictions probabilistes par image (taille originale)."""
    ensure_dir(out_npz.parent)
    payload: dict[str, Any] = {}
    for idx, r in enumerate(records):
        key = f"img_{idx:03d}"
        payload[f"{key}__id"] = np.array([r["image_id"]])
        payload[f"{key}__prob"] = r["prob_map"].astype(np.float16)
        payload[f"{key}__gt"] = r["gt_mask"].astype(np.uint8)
        if "cls_prob" in r:
            payload[f"{key}__cls"] = np.array([r["cls_prob"]], dtype=np.float32)
    np.savez_compressed(out_npz, **payload)


def _load_records_npz(npz_path: Path, split_df: pd.DataFrame) -> list[dict[str, Any]]:
    data = np.load(npz_path, allow_pickle=False)
    meta_map = split_df.set_index("image_id").to_dict(orient="index")
    records: list[dict[str, Any]] = []
    idx = 0
    while f"img_{idx:03d}__id" in data:
        key = f"img_{idx:03d}"
        img_id = str(data[f"{key}__id"][0])
        prob_map = data[f"{key}__prob"].astype(np.float32)
        gt_mask = data[f"{key}__gt"].astype(np.uint8)
        row_meta = meta_map[img_id]
        rec: dict[str, Any] = {
            "image_id": img_id,
            "category": str(row_meta["category"]),
            "label_binary": int(row_meta["label_binary"]),
            "size_group": str(row_meta.get("size_group", "unknown")),
            "group_id": int(row_meta.get("group_id", idx)),
            "prob_map": prob_map,
            "gt_mask": gt_mask,
        }
        if f"{key}__cls" in data:
            rec["cls_prob"] = float(data[f"{key}__cls"][0])
        records.append(rec)
        idx += 1
    return records


def _batch_cfg_for_res(cfg: dict[str, Any], resolution: int, cloud_profile: bool) -> tuple[int, int]:
    eff_bs = int(cfg["training"]["effective_batch_size"])
    if cloud_profile:
        phys_bs = 16 if resolution <= 256 else 4
    else:
        phys_bs = int(cfg["training"]["batch_by_resolution"].get(resolution, 8))
    return phys_bs, eff_bs


def _build_torch_model(
    arch_name: str,
    base_channels: int = 32,
    with_cls_head: bool = False,
    pretrained_encoder: str = "resnet34",
    pretrained_weights: str | None = "imagenet",
) -> tuple[torch.nn.Module, str]:
    if arch_name == "simple_cnn":
        return SimpleCNN(base_channels=16, with_cls_head=with_cls_head), "zero_one"
    if arch_name == "unet":
        return UNet(base_channels=base_channels, with_cls_head=with_cls_head), "zero_one"
    if arch_name == "unetplusplus":
        return UNetPlusPlus(base_channels=base_channels, with_cls_head=with_cls_head), "zero_one"
    if arch_name == "pretrained_unet":
        return (
            PretrainedUNetFamily(
                arch="unet",
                encoder_name=pretrained_encoder,
                encoder_weights=pretrained_weights,
                with_cls_head=with_cls_head,
            ),
            "imagenet",
        )
    if arch_name == "pretrained_unetplusplus":
        return (
            PretrainedUNetFamily(
                arch="unetplusplus",
                encoder_name=pretrained_encoder,
                encoder_weights=pretrained_weights,
                with_cls_head=with_cls_head,
            ),
            "imagenet",
        )
    raise ValueError(f"Architecture inconnue : {arch_name}")


def run_single_torch_experiment(
    run_id: str,
    arch_name: str,
    loss_name: str,
    split_df: pd.DataFrame,
    cfg: dict[str, Any],
    runs_dir: Path,
    resolution: int,
    seed: int,
    base_channels: int = 32,
    with_cls_head: bool = False,
    loss_kwargs: dict[str, Any] | None = None,
    cloud_profile: bool = False,
    force: bool = False,
    device: torch.device | None = None,
    measure_cpu_latency: bool = True,
) -> dict[str, Any]:
    """Exécute ou recharge un run PyTorch complet avec sauvegarde incrémentale."""
    run_dir = ensure_dir(runs_dir / run_id)
    summary_path = run_dir / "summary.json"
    val_npz = run_dir / "val_predictions.npz"
    test_npz = run_dir / "test_predictions.npz"

    if (not force) and summary_path.exists() and val_npz.exists() and test_npz.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        print(f"[CACHE] {run_id} (Val Dice={cached['val_summary']['dice']:.4f}, Test Dice={cached['test_summary']['dice']:.4f})")
        return cached

    phys_bs, eff_bs = _batch_cfg_for_res(cfg, resolution, cloud_profile)
    # Pour ResNet34 U-Net++ à 512x512 sur 4 Go VRAM, garder phys_bs=2
    if arch_name.startswith("pretrained") and not cloud_profile and resolution >= 256:
        phys_bs = min(phys_bs, 4 if resolution == 256 else 2)

    model, norm_mode = _build_torch_model(
        arch_name,
        base_channels=base_channels,
        with_cls_head=with_cls_head,
        pretrained_encoder=cfg["models"]["pretrained_encoder"],
        pretrained_weights=cfg["models"].get("pretrained_weights", "imagenet"),
    )
    n_params = count_parameters(model, trainable_only=True)
    loss_fn = build_loss(loss_name, **(loss_kwargs or {}))

    print(
        f"[RUN] {run_id} | arch={arch_name}(C={base_channels}) | loss={loss_name} | "
        f"res={resolution} | seed={seed} | params={n_params:,} | bs={phys_bs}/{eff_bs}"
    )

    res = train_segmentation_model(
        model=model,
        loss_fn=loss_fn,
        split_df=split_df,
        target_size=resolution,
        normalize_mode=norm_mode,
        max_epochs=int(cfg["training"]["max_epochs"]),
        patience=int(cfg["training"]["patience"]),
        lr=float(cfg["training"]["lr"]),
        min_lr=float(cfg["training"]["min_lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        batch_size=phys_bs,
        effective_batch_size=eff_bs,
        seed=seed,
        device=device,
        use_amp=bool(cfg["training"]["amp"]),
        grad_clip=float(cfg["training"]["grad_clip"]),
        checkpoint_path=run_dir / "best_weights.pt",
        measure_cpu_latency=measure_cpu_latency,
    )

    res["history"].to_csv(run_dir / "history.csv", index=False)

    val_df_img, val_summary = evaluate_predictions_dataframe(
        res["val_records"], threshold=0.5, min_cc_area=0
    )
    test_df_img, test_summary = evaluate_predictions_dataframe(
        res["test_records"], threshold=0.5, min_cc_area=0
    )

    val_df_img.to_csv(run_dir / "val_per_image.csv", index=False)
    test_df_img.to_csv(run_dir / "test_per_image.csv", index=False)
    _save_records_npz(res["val_records"], val_npz)
    _save_records_npz(res["test_records"], test_npz)

    pos_test = test_df_img[test_df_img["label_binary"] == 1]
    _, ci_lo, ci_hi = bootstrap_ci_metric(
        pos_test["dice"].to_numpy(),
        group_ids=pos_test["image_id"].to_numpy(),
        n_bootstrap=int(cfg["evaluation"]["bootstrap_samples"]),
        seed=seed,
    )

    val_cls_cal = None
    test_cls_cal = None
    if res["val_records"] and "cls_prob" in res["val_records"][0]:
        val_cls_cal = compute_binary_calibration_metrics(
            np.array([r["label_binary"] for r in res["val_records"]]),
            np.array([r["cls_prob"] for r in res["val_records"]]),
        )
        test_cls_cal = compute_binary_calibration_metrics(
            np.array([r["label_binary"] for r in res["test_records"]]),
            np.array([r["cls_prob"] for r in res["test_records"]]),
        )

    payload = {
        "run_id": run_id,
        "arch": arch_name,
        "loss": loss_name,
        "loss_kwargs": loss_kwargs or {},
        "resolution": int(resolution),
        "seed": int(seed),
        "base_channels": int(base_channels),
        "with_cls_head": bool(with_cls_head),
        "n_params": int(n_params),
        "best_epoch": res["best_epoch"],
        "epochs_ran": res["epochs_ran"],
        "train_time_sec": res["train_time_sec"],
        "gpu_latency": res["gpu_latency"],
        "cpu_latency": res["cpu_latency"],
        "val_summary": val_summary,
        "test_summary": {**test_summary, "dice_boot_ci_low": ci_lo, "dice_boot_ci_high": ci_hi},
        "val_cls_calibration": val_cls_cal,
        "test_cls_calibration": test_cls_cal,
    }
    save_json(payload, summary_path)
    print(
        f"  -> best_ep={res['best_epoch']}/{res['epochs_ran']} | "
        f"Val Dice={val_summary['dice']:.4f} | Test Dice={test_summary['dice']:.4f} | "
        f"Test Small={test_summary['dice_small']:.4f} | FA={test_summary['false_alarm_rate']*100:.1f}%"
    )
    return payload


def run_classic_baselines(
    split_df: pd.DataFrame,
    cfg: dict[str, Any],
    runs_dir: Path,
    resolution: int,
    seed: int = 42,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Exécute Otsu (12 configs) et Random Forest (10 descripteurs)."""
    results: list[dict[str, Any]] = []
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_gt = _build_gt_cache(val_df)
    test_gt = _build_gt_cache(test_df)

    # 1. Otsu
    otsu_id = f"otsu_res{resolution}_s{seed}"
    otsu_dir = ensure_dir(runs_dir / otsu_id)
    if (not force) and (otsu_dir / "summary.json").exists():
        with open(otsu_dir / "summary.json", "r", encoding="utf-8") as f:
            results.append(json.load(f))
    else:
        print(f"[RUN] {otsu_id}")
        t0 = time.perf_counter()
        otsu = OtsuBaseline()
        tune_info = otsu.fit(val_df, target_size=resolution)
        fit_sec = time.perf_counter() - t0

        def _eval_otsu(sub_df: pd.DataFrame, gt_cache: dict[str, np.ndarray]) -> list[dict[str, Any]]:
            recs = []
            for _, row in sub_df.iterrows():
                img_id = str(row["image_id"])
                img = load_image_rgb(row["image_path"])
                prob = otsu.predict_probs_original(img, target_size=resolution)
                recs.append(
                    {
                        "image_id": img_id,
                        "category": str(row["category"]),
                        "label_binary": int(row["label_binary"]),
                        "size_group": str(row["size_group"]),
                        "prob_map": prob,
                        "gt_mask": gt_cache[img_id],
                    }
                )
            return recs

        val_recs = _eval_otsu(val_df, val_gt)
        test_recs = _eval_otsu(test_df, test_gt)
        sample_img = load_image_rgb(val_df.iloc[0]["image_path"])
        cpu_lat = measure_inference_latency(
            lambda: otsu.predict_probs_original(sample_img, target_size=resolution),
            n_warmup=3,
            n_runs=16,
            sync_cuda=False,
        )
        v_df, v_sum = evaluate_predictions_dataframe(val_recs, threshold=0.5)
        t_df, t_sum = evaluate_predictions_dataframe(test_recs, threshold=0.5)
        v_df.to_csv(otsu_dir / "val_per_image.csv", index=False)
        t_df.to_csv(otsu_dir / "test_per_image.csv", index=False)
        _save_records_npz(val_recs, otsu_dir / "val_predictions.npz")
        _save_records_npz(test_recs, otsu_dir / "test_predictions.npz")
        payload = {
            "run_id": otsu_id,
            "arch": "otsu",
            "loss": "none",
            "resolution": resolution,
            "seed": seed,
            "n_params": 0,
            "train_time_sec": float(fit_sec),
            "tuning": tune_info,
            "cpu_latency": cpu_lat,
            "gpu_latency": None,
            "val_summary": v_sum,
            "test_summary": t_sum,
        }
        save_json(payload, otsu_dir / "summary.json")
        results.append(payload)
        print(f"  -> Otsu Val Dice={v_sum['dice']:.4f} | Test Dice={t_sum['dice']:.4f}")

    # 2. Random Forest
    rf_id = f"rf_res{resolution}_s{seed}"
    rf_dir = ensure_dir(runs_dir / rf_id)
    if (not force) and (rf_dir / "summary.json").exists():
        with open(rf_dir / "summary.json", "r", encoding="utf-8") as f:
            results.append(json.load(f))
    else:
        print(f"[RUN] {rf_id}")
        t0 = time.perf_counter()
        rf = RandomForestBaseline(seed=seed, n_estimators=24, max_pixels_per_class=96)
        tune_info = rf.fit(train_df, val_df, target_size=resolution)
        fit_sec = time.perf_counter() - t0

        def _eval_rf(sub_df: pd.DataFrame, gt_cache: dict[str, np.ndarray]) -> list[dict[str, Any]]:
            recs = []
            for _, row in sub_df.iterrows():
                img_id = str(row["image_id"])
                img = load_image_rgb(row["image_path"])
                prob = rf.predict_probs_original(img, target_size=resolution)
                recs.append(
                    {
                        "image_id": img_id,
                        "category": str(row["category"]),
                        "label_binary": int(row["label_binary"]),
                        "size_group": str(row["size_group"]),
                        "prob_map": prob,
                        "gt_mask": gt_cache[img_id],
                    }
                )
            return recs

        val_recs = _eval_rf(val_df, val_gt)
        test_recs = _eval_rf(test_df, test_gt)
        sample_img = load_image_rgb(val_df.iloc[0]["image_path"])
        cpu_lat = measure_inference_latency(
            lambda: rf.predict_probs_original(sample_img, target_size=resolution),
            n_warmup=2,
            n_runs=10,
            sync_cuda=False,
        )
        thr = float(rf.best_threshold)
        v_df, v_sum = evaluate_predictions_dataframe(val_recs, threshold=thr)
        t_df, t_sum = evaluate_predictions_dataframe(test_recs, threshold=thr)
        v_df.to_csv(rf_dir / "val_per_image.csv", index=False)
        t_df.to_csv(rf_dir / "test_per_image.csv", index=False)
        _save_records_npz(val_recs, rf_dir / "val_predictions.npz")
        _save_records_npz(test_recs, rf_dir / "test_predictions.npz")
        payload = {
            "run_id": rf_id,
            "arch": "random_forest",
            "loss": "gini",
            "resolution": resolution,
            "seed": seed,
            "n_params": 0,
            "train_time_sec": float(fit_sec),
            "tuning": {"best_params": tune_info["best_params"], "best_threshold": thr},
            "cpu_latency": cpu_lat,
            "gpu_latency": None,
            "val_summary": v_sum,
            "test_summary": t_sum,
        }
        save_json(payload, rf_dir / "summary.json")
        results.append(payload)
        print(f"  -> RF (thr={thr}) Val Dice={v_sum['dice']:.4f} | Test Dice={t_sum['dice']:.4f}")

    return results


def run_yolo_baseline(
    split_df: pd.DataFrame,
    cfg: dict[str, Any],
    runs_dir: Path,
    resolution: int,
    seed: int = 42,
    pretrained: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Entraîne et évalue YOLO11n-seg (préentraîné ou from scratch) sur la partition figée."""
    tag = "pretrained" if pretrained else "scratch"
    run_id = f"yolo11n_seg_{tag}_res{resolution}_s{seed}"
    run_dir = ensure_dir(runs_dir / run_id)
    summary_path = run_dir / "summary.json"
    if (not force) and summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"[RUN] {run_id}")
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_gt = _build_gt_cache(val_df)
    test_gt = _build_gt_cache(test_df)

    t0 = time.perf_counter()
    device_arg: str | int = 0 if torch.cuda.is_available() else "cpu"
    yolo_res = run_yolo_seg_experiment(
        split_df=split_df,
        work_dir=run_dir,
        target_size=resolution,
        epochs=int(cfg["training"]["max_epochs"]),
        patience=int(cfg["training"]["patience"]),
        batch_size=16 if resolution <= 256 else 8,
        seed=seed,
        pretrained=pretrained,
        device=device_arg,
    )
    train_sec = time.perf_counter() - t0

    def _to_records(sub_df: pd.DataFrame, preds_map: dict[str, Any], gt_map: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        recs = []
        for _, row in sub_df.iterrows():
            img_id = str(row["image_id"])
            p_entry = preds_map[img_id]
            recs.append(
                {
                    "image_id": img_id,
                    "category": str(row["category"]),
                    "label_binary": int(row["label_binary"]),
                    "size_group": str(row["size_group"]),
                    "prob_map": p_entry["prob_map"],
                    "gt_mask": gt_map[img_id],
                    "custom_instances": p_entry["instances"],
                }
            )
        return recs

    val_recs = _to_records(val_df, yolo_res["val_predictions"], val_gt)
    test_recs = _to_records(test_df, yolo_res["test_predictions"], test_gt)

    # Sélection du meilleur seuil de confiance uniquement sur validation
    best_thr = 0.25
    best_v_dice = -1.0
    for thr in (0.05, 0.15, 0.25, 0.35, 0.50):
        _, vs = evaluate_predictions_dataframe(val_recs, threshold=thr, compute_heavy_metrics=False)
        if vs["dice"] > best_v_dice:
            best_v_dice = vs["dice"]
            best_thr = thr

    v_df, v_sum = evaluate_predictions_dataframe(val_recs, threshold=best_thr)
    t_df, t_sum = evaluate_predictions_dataframe(test_recs, threshold=best_thr)
    v_df.to_csv(run_dir / "val_per_image.csv", index=False)
    t_df.to_csv(run_dir / "test_per_image.csv", index=False)
    _save_records_npz(val_recs, run_dir / "val_predictions.npz")
    _save_records_npz(test_recs, run_dir / "test_predictions.npz")

    # Latence sur 1 image
    sample_img = str(list((run_dir / "yolo_dataset" / "images" / "val").glob("*.png"))[0])
    ymodel = yolo_res["model"]
    gpu_lat = None
    if torch.cuda.is_available():
        gpu_lat = measure_inference_latency(
            lambda: ymodel.predict(source=sample_img, imgsz=resolution, conf=best_thr, verbose=False, device=0),
            n_warmup=3,
            n_runs=16,
            sync_cuda=True,
        )
    cpu_lat = measure_inference_latency(
        lambda: ymodel.predict(source=sample_img, imgsz=resolution, conf=best_thr, verbose=False, device="cpu"),
        n_warmup=2,
        n_runs=10,
        sync_cuda=False,
    )

    n_params = sum(p.numel() for p in ymodel.model.parameters())
    history_path = Path(yolo_res["best_weights"]).parents[1] / "results.csv"
    epochs_ran = len(pd.read_csv(history_path)) if history_path.is_file() else None
    payload = {
        "run_id": run_id,
        "arch": f"yolo11n_seg_{tag}",
        "loss": "yolo_default",
        "resolution": resolution,
        "seed": seed,
        "n_params": int(n_params),
        "best_conf_threshold_val": best_thr,
        "epochs_ran": epochs_ran,
        "train_time_sec": float(train_sec),
        "gpu_latency": gpu_lat,
        "cpu_latency": cpu_lat,
        "val_summary": v_sum,
        "test_summary": t_sum,
    }
    save_json(payload, summary_path)
    print(f"  -> {run_id} (conf={best_thr}) Val Dice={v_sum['dice']:.4f} | Test Dice={t_sum['dice']:.4f}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution complète des expériences MedVision Smart.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "baselines", "resolutions", "fair", "losses", "ara_tune", "ablation", "postprocess", "external"],
    )
    parser.add_argument("--external-dir", type=str, default=None, help="Dossier externe (images/ et masks/) pour --stage external.")
    parser.add_argument("--external-name", type=str, default="external", help="Nom du jeu externe (ex: BrEaST, BUS-UCLM).")
    parser.add_argument("--ara-arch", type=str, default="unetplusplus", choices=["unetplusplus", "pretrained_unetplusplus"])
    parser.add_argument("--all-ablation-multiseed", action="store_true", help="Répéter toutes les 7 variantes sur 3 graines.")
    parser.add_argument("--cloud", action="store_true", help="Profil batch GPU 16 Go (Colab/Kaggle).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["default_seed"]))
    device = get_device(prefer_cuda=True)
    print(f"Périphérique actif : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    out_dir = ensure_dir(cfg["project"]["output_dir"])
    runs_dir = ensure_dir(out_dir / "runs")
    tables_dir = ensure_dir(out_dir / "tables")

    split_path = out_dir / "splits" / "busi_partitions.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"{split_path} introuvable. Exécutez d'abord scripts/prepare_data.py.")
    split_df = pd.read_csv(split_path)

    main_res = int(cfg["data"]["main_resolution"])
    seeds = [int(s) for s in cfg["project"]["seeds"]]
    s0 = seeds[0]
    base_c = int(cfg["models"]["base_channels_fair"])

    def _run_stage(name: str) -> bool:
        return args.stage in ("all", name)

    # ------------------------------------------------------------------
    # STAGE 1 : Baselines classiques + CNN simple + YOLO11n-seg
    # ------------------------------------------------------------------
    if _run_stage("baselines"):
        print("\n=== STAGE : Baselines classiques, CNN simple et YOLO11n-seg ===")
        classic_res = run_classic_baselines(split_df, cfg, runs_dir, resolution=main_res, seed=s0, force=args.force)
        cnn_res = run_single_torch_experiment(
            run_id=f"simple_cnn_c16_bcedice_res{main_res}_s{s0}",
            arch_name="simple_cnn",
            loss_name="bce_dice",
            split_df=split_df,
            cfg=cfg,
            runs_dir=runs_dir,
            resolution=main_res,
            seed=s0,
            base_channels=16,
            cloud_profile=args.cloud,
            force=args.force,
            device=device,
        )
        yolo_scratch = run_yolo_baseline(
            split_df, cfg, runs_dir, resolution=main_res, seed=s0, pretrained=False, force=args.force
        )
        yolo_pre = run_yolo_baseline(
            split_df, cfg, runs_dir, resolution=main_res, seed=s0, pretrained=True, force=args.force
        )
        _export_summary_table(classic_res + [cnn_res, yolo_scratch, yolo_pre], tables_dir / "baselines_summary.csv")

    # ------------------------------------------------------------------
    # STAGE 2 : Étude des résolutions (96, 128, 256, 512) sur U-Net++
    # ------------------------------------------------------------------
    if _run_stage("resolutions"):
        print("\n=== STAGE : Comparaison des résolutions (96, 128, 256, 512) sur U-Net++ ===")
        res_runs = []
        for r in cfg["data"]["resolutions"]:
            res_runs.append(
                run_single_torch_experiment(
                    run_id=f"unetpp_c{base_c}_bcedice_res{int(r)}_s{s0}",
                    arch_name="unetplusplus",
                    loss_name="bce_dice",
                    split_df=split_df,
                    cfg=cfg,
                    runs_dir=runs_dir,
                    resolution=int(r),
                    seed=s0,
                    base_channels=base_c,
                    cloud_profile=args.cloud,
                    force=args.force,
                    device=device,
                )
            )
        _export_summary_table(res_runs, tables_dir / "resolution_comparison.csv")

    # ------------------------------------------------------------------
    # STAGE 3 : Comparaison équitable U-Net vs U-Net++ (C=16, C=32, ResNet34)
    # ------------------------------------------------------------------
    if _run_stage("fair"):
        print("\n=== STAGE : Comparaison équitable U-Net vs U-Net++ (scratch & préentraîné) ===")
        fair_runs = []
        for c in (base_c, int(cfg["models"]["base_channels_large"])):
            fair_runs.append(
                run_single_torch_experiment(
                    run_id=f"unet_c{c}_bcedice_res{main_res}_s{s0}",
                    arch_name="unet",
                    loss_name="bce_dice",
                    split_df=split_df,
                    cfg=cfg,
                    runs_dir=runs_dir,
                    resolution=main_res,
                    seed=s0,
                    base_channels=c,
                    cloud_profile=args.cloud,
                    force=args.force,
                    device=device,
                )
            )
            fair_runs.append(
                run_single_torch_experiment(
                    run_id=f"unetpp_c{c}_bcedice_res{main_res}_s{s0}",
                    arch_name="unetplusplus",
                    loss_name="bce_dice",
                    split_df=split_df,
                    cfg=cfg,
                    runs_dir=runs_dir,
                    resolution=main_res,
                    seed=s0,
                    base_channels=c,
                    cloud_profile=args.cloud,
                    force=args.force,
                    device=device,
                )
            )
        for arch in ("pretrained_unet", "pretrained_unetplusplus"):
            fair_runs.append(
                run_single_torch_experiment(
                    run_id=f"{arch}_resnet34_bcedice_res{main_res}_s{s0}",
                    arch_name=arch,
                    loss_name="bce_dice",
                    split_df=split_df,
                    cfg=cfg,
                    runs_dir=runs_dir,
                    resolution=main_res,
                    seed=s0,
                    base_channels=base_c,
                    cloud_profile=args.cloud,
                    force=args.force,
                    device=device,
                )
            )
        _export_summary_table(fair_runs, tables_dir / "fair_architecture_comparison.csv")

    # ------------------------------------------------------------------
    # STAGE 4 : Comparaison systématique des fonctions de perte sur U-Net++
    # ------------------------------------------------------------------
    if _run_stage("losses"):
        print("\n=== STAGE : Comparaison des fonctions de perte sur U-Net++ ===")
        loss_specs: list[tuple[str, str, dict[str, Any]]] = [
            ("bce", "bce", {}),
            ("dice", "dice", {}),
            ("bce_dice", "bce_dice", {}),
            ("focal", "focal", {"focal_alpha": 0.25, "focal_gamma": 2.0}),
            ("tversky_05_05", "tversky", {"tversky_alpha": 0.5, "tversky_beta": 0.5}),
            ("tversky_07_03", "tversky", {"tversky_alpha": 0.7, "tversky_beta": 0.3}),
            ("tversky_03_07", "tversky", {"tversky_alpha": 0.3, "tversky_beta": 0.7}),
            ("focal_tversky_03_07", "focal_tversky", {"tversky_alpha": 0.3, "tversky_beta": 0.7, "focal_tversky_gamma": 1.33}),
        ]
        loss_runs = []
        for tag, lname, lkw in loss_specs:
            # Réutiliser le run bce_dice déjà calculé si c'est la même architecture
            run_id = (
                f"unetpp_c{base_c}_bcedice_res{main_res}_s{s0}"
                if tag == "bce_dice"
                else f"unetpp_c{base_c}_loss_{tag}_res{main_res}_s{s0}"
            )
            loss_runs.append(
                run_single_torch_experiment(
                    run_id=run_id,
                    arch_name="unetplusplus",
                    loss_name=lname,
                    split_df=split_df,
                    cfg=cfg,
                    runs_dir=runs_dir,
                    resolution=main_res,
                    seed=s0,
                    base_channels=base_c,
                    loss_kwargs=lkw,
                    cloud_profile=args.cloud,
                    force=args.force,
                    device=device,
                )
            )
        _export_summary_table(loss_runs, tables_dir / "loss_comparison.csv")

    # ------------------------------------------------------------------
    # STAGE 5 : Sélection des hyperparamètres ARA-U-Net++ sur Validation
    # ------------------------------------------------------------------
    ara_arch = args.ara_arch
    best_ara_params_path = tables_dir / f"ara_best_hparams_{ara_arch}.json"

    if _run_stage("ara_tune"):
        print(f"\n=== STAGE : Réglage des hyperparamètres ARA ({ara_arch}) sur validation ===")
        tune_rows: list[dict[str, Any]] = []

        # 5a. Choix de tau pour Tversky adaptatif (Variante A)
        best_tau = float(cfg["ara"]["tau_default"])
        best_tau_score = -1.0
        for tau in cfg["ara"]["tau_grid"]:
            res = run_single_torch_experiment(
                run_id=f"tune_{ara_arch}_tau{tau}_res{main_res}_s{s0}",
                arch_name=ara_arch,
                loss_name="ablation_var_a_adapt",
                split_df=split_df,
                cfg=cfg,
                runs_dir=runs_dir,
                resolution=main_res,
                seed=s0,
                base_channels=base_c,
                loss_kwargs={"tau": float(tau)},
                cloud_profile=args.cloud,
                force=args.force,
                device=device,
                measure_cpu_latency=False,
            )
            score = res["val_summary"]["dice"] + 0.5 * res["val_summary"]["dice_small"]
            tune_rows.append({"param": "tau", "value": tau, **res["val_summary"]})
            if score > best_tau_score:
                best_tau_score = score
                best_tau = float(tau)

        # 5b. Choix du ratio Top-K pour HNM (1%, 5%, 10%, 100%)
        best_ratio = float(cfg["ara"]["hnm_ratio_default"])
        best_ratio_score = -1.0
        for ratio in cfg["ara"]["hnm_ratio_grid"]:
            res = run_single_torch_experiment(
                run_id=f"tune_{ara_arch}_hnm{ratio}_res{main_res}_s{s0}",
                arch_name=ara_arch,
                loss_name="ablation_var_b_hn",
                split_df=split_df,
                cfg=cfg,
                runs_dir=runs_dir,
                resolution=main_res,
                seed=s0,
                base_channels=base_c,
                loss_kwargs={"hnm_ratio": float(ratio), "lambda_hn": 1.0, "tversky_alpha": 0.3, "tversky_beta": 0.7},
                cloud_profile=args.cloud,
                force=args.force,
                device=device,
                measure_cpu_latency=False,
            )
            score = res["val_summary"]["dice"] - 0.25 * res["val_summary"]["false_alarm_rate"]
            tune_rows.append({"param": "hnm_ratio", "value": ratio, **res["val_summary"]})
            if score > best_ratio_score:
                best_ratio_score = score
                best_ratio = float(ratio)

        # 5c. Choix de (lambda_hn, mu_cls) sur ARA complet (sur validation)
        best_lam = float(cfg["ara"]["lambda_hn_default"])
        best_mu = float(cfg["ara"]["mu_cls_default"])
        best_lm_score = -1.0
        for lam, mu in cfg["ara"]["lambda_mu_pairs"]:
            res = run_single_torch_experiment(
                run_id=f"tune_{ara_arch}_lam{lam}_mu{mu}_res{main_res}_s{s0}",
                arch_name=ara_arch,
                loss_name="ara_full",
                split_df=split_df,
                cfg=cfg,
                runs_dir=runs_dir,
                resolution=main_res,
                seed=s0,
                base_channels=base_c,
                with_cls_head=True,
                loss_kwargs={
                    "tau": best_tau,
                    "hnm_ratio": best_ratio,
                    "lambda_hn": float(lam),
                    "mu_cls": float(mu),
                },
                cloud_profile=args.cloud,
                force=args.force,
                device=device,
                measure_cpu_latency=False,
            )
            # Critère de sélection sur validation : équilibre Dice global, petites lésions et suppression des FA
            score = (
                res["val_summary"]["dice"]
                + 0.3 * res["val_summary"]["dice_small"]
                - 0.25 * res["val_summary"]["false_alarm_rate"]
            )
            tune_rows.append({"param": f"lam{lam}_mu{mu}", "value": 1.0, **res["val_summary"]})
            if score > best_lm_score:
                best_lm_score = score
                best_lam = float(lam)
                best_mu = float(mu)

        pd.DataFrame(tune_rows).to_csv(tables_dir / f"ara_tuning_val_{ara_arch}.csv", index=False)
        best_hparams = {"tau": best_tau, "hnm_ratio": best_ratio, "lambda_hn": best_lam, "mu_cls": best_mu}
        save_json(best_hparams, best_ara_params_path)
        print("Meilleurs hyperparamètres ARA sur validation :", best_hparams)

    # ------------------------------------------------------------------
    # STAGE 6 : Étude d'ablation complète (7 configs x 3 graines)
    # ------------------------------------------------------------------
    if _run_stage("ablation"):
        print(f"\n=== STAGE : Étude d'ablation multi-graines ({ara_arch}, graines={seeds}) ===")
        if best_ara_params_path.exists():
            with open(best_ara_params_path, "r", encoding="utf-8") as f:
                hp = json.load(f)
        else:
            hp = {
                "tau": float(cfg["ara"]["tau_default"]),
                "hnm_ratio": float(cfg["ara"]["hnm_ratio_default"]),
                "lambda_hn": float(cfg["ara"]["lambda_hn_default"]),
                "mu_cls": float(cfg["ara"]["mu_cls_default"]),
            }

        # Configs exactes du tableau Section 4.1 (+ U-Net multi-graines en référence)
        ablation_specs: list[tuple[str, str, str, bool, dict[str, Any]]] = [
            ("U-Net (BCE + Dice)", "unet" if ara_arch == "unetplusplus" else "pretrained_unet", "ablation_bce_dice", False, {}),
            ("U-Net++ (BCE + Dice)", ara_arch, "ablation_bce_dice", False, {}),
            (
                "U-Net++ (BCE + Tversky fixe)",
                ara_arch,
                "ablation_bce_tversky_fixed",
                False,
                {"tversky_alpha": 0.3, "tversky_beta": 0.7},
            ),
            ("Variante A (Adaptation)", ara_arch, "ablation_var_a_adapt", False, {"tau": hp["tau"]}),
            (
                "Variante B (HN)",
                ara_arch,
                "ablation_var_b_hn",
                False,
                {
                    "tversky_alpha": 0.3,
                    "tversky_beta": 0.7,
                    "hnm_ratio": hp["hnm_ratio"],
                    "lambda_hn": hp["lambda_hn"],
                },
            ),
            (
                "Variante C (Classification)",
                ara_arch,
                "ablation_var_c_cls",
                True,
                {"tversky_alpha": 0.3, "tversky_beta": 0.7, "mu_cls": hp["mu_cls"]},
            ),
            (
                "Variante D (Adapt. + HN)",
                ara_arch,
                "ablation_var_d_adapt_hn",
                False,
                {"tau": hp["tau"], "hnm_ratio": hp["hnm_ratio"], "lambda_hn": hp["lambda_hn"]},
            ),
            (
                "ARA-U-Net++ (Complet)",
                ara_arch,
                "ara_full",
                True,
                {
                    "tau": hp["tau"],
                    "hnm_ratio": hp["hnm_ratio"],
                    "lambda_hn": hp["lambda_hn"],
                    "mu_cls": hp["mu_cls"],
                },
            ),
        ]

        ablation_agg_rows: list[dict[str, Any]] = []
        per_seed_rows: list[dict[str, Any]] = []
        core_multiseed_losses = {
            "ablation_bce_dice",
            "ablation_bce_tversky_fixed",
            "ablation_var_d_adapt_hn",
            "ara_full",
        }

        for label, arch_i, loss_i, cls_head, lkw in ablation_specs:
            run_seeds = seeds if (args.all_ablation_multiseed or loss_i in core_multiseed_losses) else [s0]
            seed_test_summaries: list[dict[str, Any]] = []
            seed_val_summaries: list[dict[str, Any]] = []
            for seed in run_seeds:
                slug = loss_i if not arch_i.startswith("unet_") and arch_i == ara_arch else f"{arch_i}_{loss_i}"
                run_id = f"abl_{ara_arch}_{arch_i}_{loss_i}_res{main_res}_s{seed}"
                res = run_single_torch_experiment(
                    run_id=run_id,
                    arch_name=arch_i,
                    loss_name=loss_i,
                    split_df=split_df,
                    cfg=cfg,
                    runs_dir=runs_dir,
                    resolution=main_res,
                    seed=seed,
                    base_channels=base_c,
                    with_cls_head=cls_head,
                    loss_kwargs=lkw,
                    cloud_profile=args.cloud,
                    force=args.force,
                    device=device,
                    measure_cpu_latency=(seed == s0),
                )
                seed_test_summaries.append(res["test_summary"])
                seed_val_summaries.append(res["val_summary"])
                per_seed_rows.append(
                    {
                        "label": label,
                        "run_id": run_id,
                        "seed": seed,
                        **res["test_summary"],
                    }
                )

            agg_test = aggregate_multiseed_summaries(seed_test_summaries)
            agg_val = aggregate_multiseed_summaries(seed_val_summaries)
            ablation_agg_rows.append(
                {
                    "label": label,
                    "arch": arch_i,
                    "loss": loss_i,
                    "val_dice_mean": agg_val["dice_mean"],
                    "val_dice_std": agg_val["dice_std"],
                    **agg_test,
                }
            )

        pd.DataFrame(per_seed_rows).to_csv(tables_dir / f"ablation_per_seed_{ara_arch}.csv", index=False)
        pd.DataFrame(ablation_agg_rows).to_csv(tables_dir / f"ablation_multiseed_{ara_arch}.csv", index=False)
        print("\nSynthèse ablation multi-graines :")
        print(
            pd.DataFrame(ablation_agg_rows)[
                ["label", "dice_mean", "dice_std", "dice_small_mean", "false_alarm_rate_mean", "hd95_mean"]
            ].to_string(index=False)
        )

    # ------------------------------------------------------------------
    # STAGE 7 : Post-traitement, modulation douce, tests appariés
    # ------------------------------------------------------------------
    if _run_stage("postprocess"):
        print(f"\n=== STAGE : Post-traitement, sensibilité comparable et tests appariés ({ara_arch}) ===")
        _run_postprocess_and_stats(split_df, cfg, runs_dir, tables_dir, ara_arch, main_res, seeds)

    # ------------------------------------------------------------------
    # STAGE 8 : Évaluation externe zero-retuning (BrEaST / BUS-UCLM)
    # ------------------------------------------------------------------
    if args.stage == "external":
        if not args.external_dir:
            raise ValueError("--external-dir est requis pour --stage external.")
        _run_external_evaluation(
            split_df=split_df,
            ext_dir=Path(args.external_dir),
            ext_name=args.external_name,
            runs_dir=runs_dir,
            tables_dir=tables_dir,
            ara_arch=ara_arch,
            main_res=main_res,
            base_c=base_c,
            seed=s0,
            pretrained_encoder=cfg["models"]["pretrained_encoder"],
            device=device,
        )


def _run_external_evaluation(
    split_df: pd.DataFrame,
    ext_dir: Path,
    ext_name: str,
    runs_dir: Path,
    tables_dir: Path,
    ara_arch: str,
    main_res: int,
    base_c: int,
    seed: int,
    pretrained_encoder: str,
    device: torch.device,
) -> None:
    from medvision.data.dataset import BusiSegmentationDataset
    from medvision.data.external import check_external_overlap_with_busi, scan_external_binary_dataset
    from medvision.training.trainer import predict_dataset_original

    print(f"\n=== STAGE : Évaluation externe zero-retuning sur {ext_name} ({ext_dir}) ===")
    ext_df = scan_external_binary_dataset(ext_dir, dataset_name=ext_name)
    ext_df = check_external_overlap_with_busi(split_df, ext_df, phash_threshold=8)
    n_overlap = int((~ext_df["is_independent_from_busi"]).sum())
    print(f"Images externes : {len(ext_df)} (chevauchements potentiels avec BUSI : {n_overlap})")
    ext_df = ext_df[ext_df["is_independent_from_busi"]].reset_index(drop=True)
    ext_gt = _build_gt_cache(ext_df)

    rows = []
    for label, loss_i, cls_head in [
        ("U-Net++ (BCE+Dice)", "ablation_bce_dice", False),
        ("U-Net++ (BCE+Tversky fixe)", "ablation_bce_tversky_fixed", False),
        ("Variante D (Adapt+HN)", "ablation_var_d_adapt_hn", False),
        ("ARA-U-Net++ (Complet)", "ara_full", True),
    ]:
        rid = f"abl_{ara_arch}_{ara_arch}_{loss_i}_res{main_res}_s{seed}"
        w_path = runs_dir / rid / "best_weights.pt"
        if not w_path.exists():
            print(f"[SKIP] Poids absents : {w_path}")
            continue
        model, norm_mode = _build_torch_model(
            ara_arch,
            base_channels=base_c,
            with_cls_head=cls_head,
            pretrained_encoder=pretrained_encoder,
            pretrained_weights=None,
        )
        model.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        model = model.to(device).eval()
        ext_ds = BusiSegmentationDataset(ext_df, target_size=main_res, augment=False, normalize_mode=norm_mode, seed=seed)
        recs = predict_dataset_original(model, ext_ds, ext_gt, device=device, batch_size=8, use_amp=True)
        _, summary = evaluate_predictions_dataframe(recs, threshold=0.5, min_cc_area=0)
        rows.append({"dataset": ext_name, "model": label, "n_images": len(ext_df), **summary})

    if rows:
        out_csv = tables_dir / f"external_{ext_name}_{ara_arch}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Résultats externes sauvegardés dans {out_csv}")


def _run_postprocess_and_stats(
    split_df: pd.DataFrame,
    cfg: dict[str, Any],
    runs_dir: Path,
    tables_dir: Path,
    ara_arch: str,
    main_res: int,
    seeds: list[int],
) -> None:
    s0 = seeds[0]
    thr_grid = [float(x) for x in cfg["evaluation"]["threshold_grid"]]
    area_grid = [int(x) for x in cfg["evaluation"]["min_cc_area_grid"]]

    models_to_compare = {
        "U-Net++ (BCE+Dice)": f"abl_{ara_arch}_{ara_arch}_ablation_bce_dice_res{main_res}_s{s0}",
        "U-Net++ (BCE+Tversky fixe)": f"abl_{ara_arch}_{ara_arch}_ablation_bce_tversky_fixed_res{main_res}_s{s0}",
        "Variante D (Adapt+HN)": f"abl_{ara_arch}_{ara_arch}_ablation_var_d_adapt_hn_res{main_res}_s{s0}",
        "ARA-U-Net++ (Complet)": f"abl_{ara_arch}_{ara_arch}_ara_full_res{main_res}_s{s0}",
    }

    val_records_map: dict[str, list[dict[str, Any]]] = {}
    test_records_map: dict[str, list[dict[str, Any]]] = {}
    for label, rid in models_to_compare.items():
        val_records_map[label] = _load_records_npz(runs_dir / rid / "val_predictions.npz", split_df)
        test_records_map[label] = _load_records_npz(runs_dir / rid / "test_predictions.npz", split_df)

    # Balayage et calibration du post-traitement sur validation -> évaluation test
    pp_rows: list[dict[str, Any]] = []
    sweeps_dir = ensure_dir(tables_dir / "sweeps")
    for label, v_recs in val_records_map.items():
        t_recs = test_records_map[label]
        sw = sweep_postprocessing_on_validation(v_recs, thr_grid, area_grid, min_sensitivity_img=0.88)
        sw["sweep"].to_csv(
            sweeps_dir / f"{label.replace(' ', '_').replace('+', 'p').replace('(', '').replace(')', '')}.csv",
            index=False,
        )

        # Brut (0.5, 0)
        _, raw_test = evaluate_predictions_dataframe(t_recs, threshold=0.5, min_cc_area=0)
        pp_rows.append({"model": label, "postprocess": "Brut (0.5, area=0)", "threshold": 0.5, "min_cc_area": 0, **raw_test})

        # Calibré meilleur compromis sur val
        bp = sw["best_balanced_params"]
        _, bal_test = evaluate_predictions_dataframe(t_recs, threshold=bp["threshold"], min_cc_area=bp["min_cc_area"])
        pp_rows.append(
            {
                "model": label,
                "postprocess": f"Calibré val (thr={bp['threshold']}, area={bp['min_cc_area']})",
                "threshold": bp["threshold"],
                "min_cc_area": bp["min_cc_area"],
                **bal_test,
            }
        )

    # Test séparé de la modulation douce par cls_prob sur ARA-U-Net++ (calibrée sur val)
    ara_val = val_records_map["ARA-U-Net++ (Complet)"]
    ara_test = test_records_map["ARA-U-Net++ (Complet)"]
    if "cls_prob" in ara_val[0]:
        best_gamma, best_floor, best_v_score = 0.5, 0.25, -1.0
        for gamma in (0.25, 0.5, 1.0):
            for floor in (0.15, 0.25, 0.50):
                mod_val = [{**r, "prob_map": apply_soft_cls_modulation(r["prob_map"], r["cls_prob"], gamma, floor)} for r in ara_val]
                _, vs = evaluate_predictions_dataframe(mod_val, threshold=0.5, min_cc_area=0)
                sc = vs["dice"] - 0.2 * vs["false_alarm_rate"]
                if sc > best_v_score:
                    best_v_score, best_gamma, best_floor = sc, gamma, floor
        mod_test = [{**r, "prob_map": apply_soft_cls_modulation(r["prob_map"], r["cls_prob"], best_gamma, best_floor)} for r in ara_test]
        _, mod_summary = evaluate_predictions_dataframe(mod_test, threshold=0.5, min_cc_area=0)
        pp_rows.append(
            {
                "model": "ARA-U-Net++ (Complet)",
                "postprocess": f"Modulation douce (gamma={best_gamma}, floor={best_floor})",
                "threshold": 0.5,
                "min_cc_area": 0,
                **mod_summary,
            }
        )

    pd.DataFrame(pp_rows).to_csv(tables_dir / f"postprocess_comparison_{ara_arch}.csv", index=False)

    # Comparaison à sensibilité image comparable (90 % et 95 %)
    comp_90 = compare_at_comparable_sensitivity(test_records_map, target_sensitivity_img=0.90)
    comp_90.to_csv(tables_dir / f"comparable_sensitivity_90_{ara_arch}.csv", index=False)

    # Tests appariés ΔDice (multi-graines regroupées sur les images de test positives)
    paired_rows: list[dict[str, Any]] = []
    base_rid_prefix = f"abl_{ara_arch}_{ara_arch}_ablation_bce_dice_res{main_res}"
    fix_rid_prefix = f"abl_{ara_arch}_{ara_arch}_ablation_bce_tversky_fixed_res{main_res}"
    ara_rid_prefix = f"abl_{ara_arch}_{ara_arch}_ara_full_res{main_res}"
    vard_rid_prefix = f"abl_{ara_arch}_{ara_arch}_ablation_var_d_adapt_hn_res{main_res}"

    for comp_name, p_a, p_b in [
        ("ARA-U-Net++ vs U-Net++ (BCE+Dice)", ara_rid_prefix, base_rid_prefix),
        ("ARA-U-Net++ vs U-Net++ (BCE+Tversky fixe)", ara_rid_prefix, fix_rid_prefix),
        ("Variante D vs U-Net++ (BCE+Dice)", vard_rid_prefix, base_rid_prefix),
    ]:
        dices_a_all, dices_b_all, gids_all = [], [], []
        dices_a_small, dices_b_small, gids_small = [], [], []
        for s in seeds:
            df_a = pd.read_csv(runs_dir / f"{p_a}_s{s}" / "test_per_image.csv")
            df_b = pd.read_csv(runs_dir / f"{p_b}_s{s}" / "test_per_image.csv")
            pos_a = df_a[df_a["label_binary"] == 1].reset_index(drop=True)
            pos_b = df_b[df_b["label_binary"] == 1].reset_index(drop=True)
            dices_a_all.append(pos_a["dice"].to_numpy())
            dices_b_all.append(pos_b["dice"].to_numpy())
            gids_all.append(pos_a["image_id"].to_numpy())

            sm_a = pos_a[pos_a["size_group"] == "small"]
            sm_b = pos_b[pos_b["size_group"] == "small"]
            dices_a_small.append(sm_a["dice"].to_numpy())
            dices_b_small.append(sm_b["dice"].to_numpy())
            gids_small.append(sm_a["image_id"].to_numpy())

        stat_all = paired_bootstrap_dice_diff(
            np.concatenate(dices_a_all), np.concatenate(dices_b_all), group_ids=np.concatenate(gids_all)
        )
        stat_small = paired_bootstrap_dice_diff(
            np.concatenate(dices_a_small), np.concatenate(dices_b_small), group_ids=np.concatenate(gids_small)
        )
        paired_rows.append({"comparison": comp_name, "subset": "all_positive_3seeds", **stat_all})
        paired_rows.append({"comparison": comp_name, "subset": "small_lesions_3seeds", **stat_small})

    pd.DataFrame(paired_rows).to_csv(tables_dir / f"paired_stats_{ara_arch}.csv", index=False)


def _export_summary_table(run_payloads: list[dict[str, Any]], out_csv: Path) -> None:
    rows = []
    for p in run_payloads:
        vs = p["val_summary"]
        ts = p["test_summary"]
        rows.append(
            {
                "run_id": p["run_id"],
                "arch": p["arch"],
                "loss": p["loss"],
                "resolution": p["resolution"],
                "seed": p["seed"],
                "n_params": p["n_params"],
                "epochs_ran": p.get("epochs_ran"),
                "best_epoch": p.get("best_epoch"),
                "train_time_sec": p.get("train_time_sec"),
                "gpu_ms": p["gpu_latency"]["mean_ms"] if p.get("gpu_latency") else None,
                "cpu_ms": p["cpu_latency"]["mean_ms"] if p.get("cpu_latency") else None,
                "val_dice": vs["dice"],
                "test_dice": ts["dice"],
                "test_iou": ts["iou"],
                "test_precision": ts["precision"],
                "test_recall": ts["recall"],
                "test_acc": ts["accuracy"],
                "test_hd95": ts["hd95"],
                "test_assd": ts["assd"],
                "test_dice_benign": ts["dice_benign"],
                "test_dice_malignant": ts["dice_malignant"],
                "test_dice_small": ts["dice_small"],
                "test_dice_medium": ts["dice_medium"],
                "test_dice_large": ts["dice_large"],
                "test_fa_rate": ts["false_alarm_rate"],
                "test_fa_sig_rate": ts["false_alarm_significant_rate"],
                "test_fp_area_px_norm": ts["mean_fp_area_px_normal"],
                "test_missed_lesions": ts["missed_lesion_count"],
                "test_ap50": ts["ap50"],
                "test_ap50_95": ts["ap50_95"],
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
