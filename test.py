"""Independent test entry point for AOP-DMMG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.dataset import RESIDUE_TO_IDX, AOPDataset, read_fasta
from src.metrics import compute_binary_metrics, format_metrics
from src.model import build_model
from src.prepare_data import balanced_dry_run_records, create_dataloader
from src.train_utils import ensure_directories, find_fold_checkpoints, load_config, load_model_weights, resolve_device, seed_everything, setup_console_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AOP-DMMG on independent test sets.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--checkpoint_dir",
        default="",
        help="Optional checkpoint directory, for example outputs/checkpoints. Defaults to pretrained models in config paths.pretrained_model_dir.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Run a lightweight loading and prediction sanity check.")
    return parser.parse_args()


def predict_probs(model: torch.nn.Module, loader, device: torch.device, max_batches: int | None = None) -> Tuple[List[float], List[int], List[str], List[str], List[int]]:
    """Predict positive-class probabilities for a DataLoader."""
    model.eval()
    probs_all: List[float] = []
    labels_all: List[int] = []
    headers_all: List[str] = []
    sequences_all: List[str] = []
    indices_all: List[int] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            sequence_mask = batch["sequence_mask"].to(device)
            structure_features = batch["structure_features"].to(device)
            structure_adjs = batch["structure_adjs"].to(device)
            residue_mask = batch["residue_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(
                input_ids,
                structure_features,
                structure_adjs,
                sequence_mask=sequence_mask,
                residue_mask=residue_mask,
            )
            probs = F.softmax(logits, dim=1)[:, 1]

            probs_all.extend(probs.detach().cpu().tolist())
            labels_all.extend(labels.detach().cpu().tolist())
            headers_all.extend(list(batch["header"]))
            sequences_all.extend(list(batch["sequence"]))
            indices_all.extend([int(x) for x in batch["index"]])

            if max_batches is not None and batch_idx >= max_batches:
                break

    return probs_all, labels_all, headers_all, sequences_all, indices_all


def evaluate_dataset(
    dataset_name: str,
    fasta_path: str,
    cfg: dict,
    checkpoint_paths: List[Path],
    device: torch.device,
    dry_run: bool,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate one independent FASTA dataset."""
    data_cfg = cfg["data"]
    test_cfg = cfg["testing"]
    records = read_fasta(fasta_path)
    if dry_run:
        records = balanced_dry_run_records(records, per_class=4)
    dataset = AOPDataset(records, max_len=int(data_cfg["max_len"]))
    batch_size = min(int(data_cfg["batch_size"]), 8) if dry_run else int(data_cfg["batch_size"])
    loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=int(data_cfg.get("num_workers", 0)), pin_memory=device.type == "cuda")

    fold_probs = []
    labels = headers = sequences = indices = None
    active_checkpoints = checkpoint_paths if bool(test_cfg.get("ensemble", True)) else checkpoint_paths[:1]

    for fold_idx, checkpoint_path in enumerate(active_checkpoints, start=1):
        model = build_model(cfg, vocab_size=len(RESIDUE_TO_IDX)).to(device)
        load_model_weights(model, checkpoint_path, device)
        probs, fold_labels, fold_headers, fold_sequences, fold_indices = predict_probs(model, loader, device, max_batches=1 if dry_run else None)
        fold_probs.append(np.asarray(probs, dtype=np.float64))
        if labels is None:
            labels = fold_labels
            headers = fold_headers
            sequences = fold_sequences
            indices = fold_indices

    final_prob = np.mean(np.stack(fold_probs, axis=0), axis=0)
    threshold = float(test_cfg["threshold"])
    pred_label = (final_prob >= threshold).astype(np.int64)
    metrics = compute_binary_metrics(labels, final_prob.tolist(), threshold=threshold)

    rows = []
    for row_idx, prob in enumerate(final_prob):
        rows.append(
            {
                "index": indices[row_idx],
                "header": headers[row_idx],
                "sequence": sequences[row_idx],
                "true_label": int(labels[row_idx]),
                "prob": float(prob),
                "pred_label": int(pred_label[row_idx]),
            }
        )
    return pd.DataFrame(rows), metrics


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    cfg = load_config(args.config, project_root)

    path_cfg = cfg["paths"]
    ensure_directories([path_cfg["output_dir"], path_cfg["prediction_dir"]])
    logger = setup_console_logger("aop_dmmg_test")

    seed_everything(int(cfg["project"]["seed"]))
    device = resolve_device(cfg["project"].get("device", "auto"))

    if args.checkpoint_dir:
        checkpoint_arg = Path(args.checkpoint_dir)
        checkpoint_dir = checkpoint_arg if checkpoint_arg.is_absolute() else project_root / checkpoint_arg
        checkpoint_dir = checkpoint_dir.resolve()
    else:
        checkpoint_dir = Path(path_cfg["pretrained_model_dir"])
    if args.dry_run and args.checkpoint_dir and (checkpoint_dir / "dry_run_model_fold1.pth").is_file():
        checkpoint_paths = [checkpoint_dir / "dry_run_model_fold1.pth"]
    else:
        checkpoint_paths = find_fold_checkpoints(checkpoint_dir, int(cfg["data"]["num_folds"]))

    logger.info("=" * 80)
    logger.info("AOP-DMMG independent testing started")
    logger.info("dry_run=%s", args.dry_run)
    logger.info("device=%s", device)
    logger.info("checkpoints=%s", [str(path) for path in checkpoint_paths])
    logger.info("running_config=%s", json.dumps(cfg, indent=2, ensure_ascii=False))

    prediction_dir = Path(path_cfg["prediction_dir"])
    prefix = "dry_run_" if args.dry_run else ""
    metric_rows = []

    for dataset_name, fasta_key, output_name in [
        ("test1", "test1_fasta", "test1_predictions.csv"),
        ("test2", "test2_fasta", "test2_predictions.csv"),
    ]:
        predictions, metrics = evaluate_dataset(dataset_name, path_cfg[fasta_key], cfg, checkpoint_paths, device, args.dry_run)
        prediction_path = prediction_dir / f"{prefix}{output_name}"
        predictions.to_csv(prediction_path, index=False)
        metric_rows.append({"dataset": dataset_name, "model": "ensemble", **metrics})
        logger.info("%s ensemble %s predictions=%s", dataset_name, format_metrics(metrics), prediction_path)
        logger.info("%s prediction preview:\n%s", dataset_name, predictions.head(5).to_string(index=False))

    metrics_path = prediction_dir / f"{prefix}test_metrics.csv"
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("Ensemble independent test metrics:\n%s", metrics_df.to_string(index=False))
    logger.info("metrics_summary=%s", metrics_path)
    logger.info("AOP-DMMG independent testing finished.")


if __name__ == "__main__":
    main()
