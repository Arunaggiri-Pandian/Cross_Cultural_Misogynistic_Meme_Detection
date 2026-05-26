"""
Batch Inference for Multi-Run Submission
CC-MMD Grand Challenge @ ICMI 2026 - Team CHMOD_777

Generates predictions from multiple trained models for multi-run submission.
"""

import os
import json
import argparse
import zipfile
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import load_all_data, MemeDataset, ID2LABEL, NUM_LABELS
from models import build_model
from inference import build_processors_from_config


BASE = "outputs/models"

# Task A (Indian partition): Tamil + Malayalam + Western dev
TASK_A_MODELS = [
    # Run 1: CLIP ViT-L + MuRIL (best for Indian languages, Mal F1=0.947)
    (f"{BASE}/clip-vit-large-patch14_20260228_132450", 0.8767),
    # Run 2: CLIP ViT-L/14 multimodal (strong cross-cultural baseline)
    (f"{BASE}/clip-vit-large-patch14_20260228_115250", 0.8763),
    # Run 3: Image-only CLIP-L (best single model overall)
    (f"{BASE}/clip-vit-large-patch14_20260228_160717", 0.8797),
]

# Task B (Cross-cultural): Tamil + Malayalam + Chinese + Western
TASK_B_MODELS = [
    # Run 1: Image-only CLIP-L (best single model, 0.8797 on all cultures)
    (f"{BASE}/clip-vit-large-patch14_20260228_160717", 0.8797),
    # Run 2: CLIP ViT-L/14 multimodal (0.8763)
    (f"{BASE}/clip-vit-large-patch14_20260228_115250", 0.8763),
    # Run 3: CLIP ViT-B/32 baseline (0.8601)
    (f"{BASE}/clip-vit-base-patch32_20260228_113034", 0.8601),
]

# Default MODELS list (used when --task not specified)
MODELS = TASK_B_MODELS


def predict_single_model(
    model_dir: str,
    test_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 16,
) -> tuple:
    """Generate predictions for a single model."""

    # Load config
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    print(f"\n  Loading model: {config.get('model_name', config.get('vision_model', 'unknown'))}")

    # Build model and load weights
    model = build_model(config)
    weights_path = os.path.join(model_dir, "best_model", "model.pt")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    # Build processors
    tokenizer, image_processor = build_processors_from_config(config)

    # Create dataset
    test_dataset = MemeDataset(
        image_paths=test_df["image_path"].tolist(),
        transcriptions=test_df["transcription"].tolist(),
        labels=None,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=config.get("max_length", 77),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Predict
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="  Predicting"):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs["logits"]

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    pred_labels = [ID2LABEL[p] for p in all_preds]
    pred_ids = [int(p) for p in all_preds]

    return pred_labels, pred_ids, all_probs


def ensemble_predictions(all_probs_list: list, weights: list = None) -> tuple:
    """Combine predictions from multiple models via weighted probability averaging."""
    import numpy as np

    n_models = len(all_probs_list)
    if weights is None:
        weights = [1.0 / n_models] * n_models

    # Normalize weights
    total = sum(weights)
    weights = [w / total for w in weights]

    # Weighted average of probabilities
    n_samples = len(all_probs_list[0])
    ensemble_probs = np.zeros((n_samples, NUM_LABELS))
    for probs, w in zip(all_probs_list, weights):
        ensemble_probs += np.array(probs) * w

    preds = np.argmax(ensemble_probs, axis=1)
    pred_labels = [ID2LABEL[p] for p in preds]
    pred_ids = [int(p) for p in preds]

    return pred_labels, pred_ids, ensemble_probs.tolist()


def main(test_dir: str, output_dir: str, team_name: str, task: str = "B",
         batch_size: int = 16, split: str = "test"):
    """Generate predictions for all models and create submission files."""

    # Select models based on task
    models = TASK_A_MODELS if task == "A" else TASK_B_MODELS

    if not models:
        print("ERROR: No models configured for this task.")
        return

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data with task-appropriate cultures
    task_cultures = {
        "A": ["tamil", "malayalam"],
        "B": ["tamil", "malayalam", "chinese", "western"],
    }
    cultures = task_cultures.get(task, None)
    print(f"\nLoading {split} data for Task {task} (cultures: {cultures})...")
    test_df = load_all_data(test_dir, split=split, cultures=cultures, task=task)
    print(f"{split.capitalize()} samples: {len(test_df)}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate predictions for each model
    results = []
    all_probs_per_model = []

    for run_num, (model_dir, dev_f1) in enumerate(models, 1):
        print(f"\n{'='*60}")
        print(f"Run {run_num}: {os.path.basename(model_dir)}")
        if dev_f1:
            print(f"Dev F1: {dev_f1:.4f}")
        print(f"{'='*60}")

        pred_labels, pred_ids, all_probs = predict_single_model(
            model_dir, test_df, device, batch_size,
        )
        all_probs_per_model.append(all_probs)

        # Create submission DataFrame
        submission_df = pd.DataFrame({
            "image_id": test_df["image_id"].tolist(),
            "label": pred_ids,
        })

        # Save CSV
        csv_name = f"{team_name}_CCMMD_Task{task}_run{run_num}.csv"
        csv_path = os.path.join(output_dir, csv_name)
        submission_df.to_csv(csv_path, index=False)

        # Create ZIP
        zip_name = f"{team_name}_CCMMD_Task{task}_run{run_num}.zip"
        zip_path = os.path.join(output_dir, zip_name)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(csv_path, csv_name)

        # Print distribution
        pred_counts = pd.Series(pred_labels).value_counts()
        print(f"\n  Prediction Distribution (Run {run_num}):")
        for label, count in pred_counts.items():
            pct = count / len(pred_labels) * 100
            print(f"    {label}: {count} ({pct:.1f}%)")

        results.append({
            "run": run_num,
            "model": os.path.basename(model_dir),
            "dev_f1": dev_f1,
            "csv": csv_path,
            "zip": zip_path,
            "distribution": pred_counts.to_dict(),
        })

        print(f"  Saved: {zip_name}")

    # Ensemble run (top-2 models by dev F1, equal weight)
    if len(all_probs_per_model) >= 2:
        print(f"\n{'='*60}")
        print(f"ENSEMBLE: Top-2 weighted average")
        print(f"{'='*60}")

        # Sort by dev F1 and pick top 2
        sorted_models = sorted(
            zip(all_probs_per_model, [m[1] for m in models]),
            key=lambda x: x[1] or 0, reverse=True
        )
        top2_probs = [sorted_models[0][0], sorted_models[1][0]]
        ens_labels, ens_ids, ens_probs = ensemble_predictions(top2_probs)

        run_num = len(models) + 1
        ens_df = pd.DataFrame({
            "image_id": test_df["image_id"].tolist(),
            "label": ens_ids,
        })
        csv_name = f"{team_name}_CCMMD_Task{task}_ensemble.csv"
        csv_path = os.path.join(output_dir, csv_name)
        ens_df.to_csv(csv_path, index=False)

        pred_counts = pd.Series(ens_labels).value_counts()
        print(f"  Prediction Distribution (Ensemble):")
        for label, count in pred_counts.items():
            pct = count / len(ens_labels) * 100
            print(f"    {label}: {count} ({pct:.1f}%)")

        results.append({
            "run": "ensemble",
            "model": "top2_equal_weight",
            "dev_f1": None,
            "csv": csv_path,
            "distribution": pred_counts.to_dict(),
        })
        print(f"  Saved: {csv_name}")

    # Evaluate against ground truth if labels available (dev split)
    if split == "dev" and "label_id" in test_df.columns:
        from sklearn.metrics import f1_score, classification_report
        print(f"\n{'='*60}")
        print("DEV SET EVALUATION (ground truth comparison)")
        print(f"{'='*60}")
        true_labels = test_df["label_id"].tolist()
        for r in results:
            preds = pd.read_csv(r["csv"])["label"].tolist()
            f1 = f1_score(true_labels, preds, average="macro")
            r["eval_f1"] = f1
            print(f"  {r['run']:>10}: Macro F1 = {f1:.4f}  (model: {r['model']})")

    # Summary
    print(f"\n{'='*60}")
    print("MULTI-RUN SUBMISSION SUMMARY")
    print(f"{'='*60}")
    print(f"Team: {team_name}")
    print(f"Task: {task}")
    print(f"Split: {split}")
    print(f"Output: {output_dir}")
    print(f"\nRuns generated:")
    for r in results:
        f1_str = f" (Dev F1: {r['dev_f1']:.4f})" if r.get("dev_f1") else ""
        eval_str = f" [Eval: {r['eval_f1']:.4f}]" if r.get("eval_f1") else ""
        print(f"  Run {r['run']}: {r['model']}{f1_str}{eval_str}")
        csv_name = os.path.basename(r.get("zip", r.get("csv", "")))
        if csv_name:
            print(f"         -> {csv_name}")

    # Save summary
    summary_path = os.path.join(output_dir, f"{team_name}_submission_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSummary saved: {summary_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch inference for multi-run submission")
    parser.add_argument("--test_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--output", type=str, default="outputs/predictions", help="Output directory")
    parser.add_argument("--team", type=str, default="CHMOD_777", help="Team name")
    parser.add_argument("--task", type=str, default="B", choices=["A", "B"], help="Task A or B")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"],
                        help="Data split (dev for dry run, test for submission)")

    args = parser.parse_args()
    main(args.test_dir, args.output, args.team, args.task, args.batch_size, args.split)
