"""Training entry point for AOP-DMMG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from src.dataset import RESIDUE_TO_IDX, AOPDataset, labels_from_records, read_fasta
from src.metrics import compute_binary_metrics, format_metrics, metric_to_score
from src.model import build_model
from src.prepare_data import balanced_dry_run_records, create_dataloader, subset_dataset
from src.train_utils import ensure_directories, load_config, resolve_device, seed_everything, setup_console_logger


BEST_METRIC_NAME = "ACC"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AOP-DMMG with five-fold cross-validation.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--dry_run", action="store_true", help="Run a lightweight data/model/training sanity check.")
    return parser.parse_args()


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train_mode: bool,
    threshold: float,
    max_batches: int | None = None,
) -> Tuple[float, Dict[str, float]]:
    """Run one training or evaluation epoch."""
    model.train() if train_mode else model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true = []
    y_prob = []

    for batch_idx, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device)
        sequence_mask = batch["sequence_mask"].to(device)
        structure_features = batch["structure_features"].to(device)
        structure_adjs = batch["structure_adjs"].to(device)
        residue_mask = batch["residue_mask"].to(device)
        labels = batch["label"].to(device)

        if train_mode and optimizer is not None:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train_mode):
            logits = model(
                input_ids,
                structure_features,
                structure_adjs,
                sequence_mask=sequence_mask,
                residue_mask=residue_mask,
            )
            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
            loss = criterion(logits, labels)

            if train_mode and optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        probs = F.softmax(logits, dim=1)[:, 1]
        y_prob.extend(probs.detach().cpu().tolist())
        y_true.extend(labels.detach().cpu().tolist())
        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        if max_batches is not None and batch_idx >= max_batches:
            break

    avg_loss = total_loss / max(total_samples, 1)
    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    return avg_loss, metrics


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    cfg = load_config(args.config, project_root)

    path_cfg = cfg["paths"]
    project_cfg = cfg["project"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    ensure_directories([path_cfg["output_dir"], path_cfg["checkpoint_dir"], path_cfg["prediction_dir"]])
    logger = setup_console_logger("aop_dmmg_train")

    seed_everything(int(project_cfg["seed"]))
    device = resolve_device(project_cfg.get("device", "auto"))

    logger.info("=" * 80)
    logger.info("AOP-DMMG training started")
    logger.info("dry_run=%s", args.dry_run)
    logger.info("device=%s", device)
    logger.info("config=%s", cfg["config_path"])
    logger.info("running_config=%s", json.dumps(cfg, indent=2, ensure_ascii=False))

    records = read_fasta(path_cfg["train_fasta"])
    if args.dry_run:
        records = balanced_dry_run_records(records, per_class=8)
        logger.info("dry_run uses %d class-balanced training records", len(records))

    dataset = AOPDataset(records, max_len=int(data_cfg["max_len"]))
    labels = np.asarray(labels_from_records(records), dtype=np.int64)
    num_folds = int(data_cfg["num_folds"])
    if args.dry_run:
        num_folds = 2

    min_class_count = int(np.bincount(labels, minlength=2).min())
    if min_class_count < num_folds:
        raise ValueError(f"Not enough samples per class for {num_folds}-fold CV. Minimum class count is {min_class_count}.")

    batch_size = int(data_cfg["batch_size"])
    if args.dry_run:
        batch_size = min(batch_size, 8)
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"
    threshold = float(train_cfg["threshold"])

    splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=int(project_cfg["seed"]))
    all_indices = np.arange(len(dataset))
    cv_metric_rows = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(all_indices, labels), start=1):
        logger.info("-" * 80)
        logger.info("fold=%d train_size=%d val_size=%d", fold_idx, len(train_idx), len(val_idx))

        model = build_model(cfg, vocab_size=len(RESIDUE_TO_IDX)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )

        train_subset = subset_dataset(dataset, train_idx)
        val_subset = subset_dataset(dataset, val_idx)
        drop_last = len(train_subset) > batch_size and len(train_subset) % batch_size == 1
        train_loader = create_dataloader(train_subset, batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
        val_loader = create_dataloader(val_subset, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

        epochs = 1 if args.dry_run else int(train_cfg["epochs"])
        patience = int(train_cfg["patience"])
        best_epoch = 0
        best_score = -1e9
        best_metrics = None
        no_improve = 0
        checkpoint_name = f"dry_run_model_fold{fold_idx}.pth" if args.dry_run else f"best_model_fold{fold_idx}.pth"
        checkpoint_path = Path(path_cfg["checkpoint_dir"]) / checkpoint_name

        for epoch in range(1, epochs + 1):
            max_batches = 1 if args.dry_run else None
            train_loss, train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, True, threshold, max_batches=max_batches)
            val_loss, val_metrics = run_epoch(model, val_loader, criterion, None, device, False, threshold, max_batches=max_batches)
            val_score = metric_to_score(val_metrics, key=BEST_METRIC_NAME)
            if np.isnan(val_metrics["AUC"]):
                logger.warning("fold=%d epoch=%d validation AUC is nan because only one class is present.", fold_idx, epoch)

            improved = val_score > best_score
            if improved:
                best_score = val_score
                best_epoch = epoch
                best_metrics = val_metrics
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch,
                        "fold": fold_idx,
                        "best_metric_name": BEST_METRIC_NAME,
                        "best_score": float(best_score),
                        "best_metrics": best_metrics,
                        "config": cfg,
                        "train_indices": np.asarray(train_idx).tolist(),
                        "val_indices": np.asarray(val_idx).tolist(),
                    },
                    checkpoint_path,
                )
                no_improve = 0
            else:
                no_improve += 1

            logger.info(
                "fold=%d epoch=%d train_loss=%.6f val_loss=%.6f train_%s val_%s best_epoch=%d best_validation_ACC=%.6f model=%s",
                fold_idx,
                epoch,
                train_loss,
                val_loss,
                format_metrics(train_metrics),
                format_metrics(val_metrics),
                best_epoch,
                best_score,
                checkpoint_path,
            )

            if no_improve >= patience:
                logger.info("fold=%d early stopping at epoch=%d best_epoch=%d", fold_idx, epoch, best_epoch)
                break

        logger.info("fold=%d finished best_epoch=%d best_metrics=%s model_saved=%s", fold_idx, best_epoch, format_metrics(best_metrics), checkpoint_path)
        if best_metrics is not None:
            cv_metric_rows.append({"fold": fold_idx, "best_epoch": best_epoch, **best_metrics})

        if args.dry_run:
            logger.info("dry_run completed after fold 1.")
            break

    if cv_metric_rows:
        cv_df = pd.DataFrame(cv_metric_rows)
        metric_cols = [col for col in cv_df.columns if col not in {"fold", "best_epoch"}]
        mean_row = {"fold": "mean", "best_epoch": ""}
        std_row = {"fold": "std", "best_epoch": ""}
        for col in metric_cols:
            mean_row[col] = float(cv_df[col].mean())
            std_row[col] = float(cv_df[col].std(ddof=0))
        summary_df = pd.concat([cv_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
        summary_path = Path(path_cfg["prediction_dir"]) / ("dry_run_cv_metrics.csv" if args.dry_run else "cv_metrics.csv")
        summary_df.to_csv(summary_path, index=False)
        logger.info("Cross-validation best validation metrics by fold:\n%s", summary_df.to_string(index=False))
        logger.info("cv_metrics_summary=%s", summary_path)

    logger.info("AOP-DMMG training finished.")


if __name__ == "__main__":
    main()
