"""
Model Analysis Tools for Cross-Cultural Misogynistic Meme Detection
CC-MMD Grand Challenge @ ICMI 2026

- Confusion matrix visualization
- Per-class and per-culture metrics
- Cross-cultural performance comparison
- Error analysis with meme visualization
"""

import os
import json
import argparse
from datetime import datetime

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_recall_fscore_support,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from data_utils import load_all_data, MemeDataset, ID2LABEL, NUM_LABELS
from models import build_model
from inference import build_processors_from_config


def analyze_model(
    model_dir: str,
    data_dir: str,
    output_dir: str,
    split_name: str = "dev",
):
    """
    Comprehensive model analysis with confusion matrix, per-culture metrics,
    and error analysis.
    """
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load config
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    # Build model and load weights
    print(f"Loading model from: {model_dir}")
    model = build_model(config)
    weights_path = os.path.join(model_dir, "best_model", "model.pt")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    # Build processors
    tokenizer, image_processor = build_processors_from_config(config)

    # Load data
    print(f"Loading {split_name} data...")
    df = load_all_data(
        data_dir, split=split_name,
        cultures=config.get("cultures"),
        task=config.get("task", "A"),
    )
    print(f"Samples: {len(df)}")

    # Create dataset
    dataset = MemeDataset(
        image_paths=df["image_path"].tolist(),
        transcriptions=df["transcription"].tolist(),
        labels=df["label_id"].tolist(),
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=config.get("max_length", 77),
    )

    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)

    # Get predictions
    all_preds = []
    all_labels = []
    all_probs = []

    print("Generating predictions...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Analyzing"):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs["logits"]

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    analysis_dir = os.path.join(output_dir, f"analysis_{split_name}_{timestamp}")
    os.makedirs(analysis_dir, exist_ok=True)

    # ========================================================================
    # Overall Metrics
    # ========================================================================
    target_names = [ID2LABEL[i] for i in range(NUM_LABELS)]

    report = classification_report(
        all_labels, all_preds,
        target_names=target_names,
        digits=4,
    )
    print(f"\nClassification Report:\n{report}")

    report_path = os.path.join(analysis_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Analysis: {split_name}\n")
        f.write(f"Model: {model_dir}\n")
        f.write(f"Samples: {len(df)}\n\n")
        f.write(report)

    # ========================================================================
    # Confusion Matrix
    # ========================================================================
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names,
    )
    plt.title(f"Confusion Matrix - {split_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(analysis_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Normalized confusion matrix
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_normalized, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names,
    )
    plt.title(f"Normalized Confusion Matrix - {split_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(analysis_dir, "confusion_matrix_normalized.png"), dpi=150)
    plt.close()

    # ========================================================================
    # Per-Class Metrics
    # ========================================================================
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None,
    )

    metrics_df = pd.DataFrame({
        "class": target_names,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })
    metrics_df.to_csv(os.path.join(analysis_dir, "per_class_metrics.csv"), index=False)

    # Overall metrics
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    accuracy = accuracy_score(all_labels, all_preds)

    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")

    # ========================================================================
    # Per-Culture Metrics
    # ========================================================================
    if "culture" in df.columns:
        print("\nPer-Culture Metrics:")
        culture_metrics = []

        for culture in df["culture"].unique():
            mask = df["culture"] == culture
            indices = mask[mask].index.tolist()

            culture_labels = [all_labels[i] for i in indices]
            culture_preds = [all_preds[i] for i in indices]

            c_f1 = f1_score(culture_labels, culture_preds, average="macro")
            c_acc = accuracy_score(culture_labels, culture_preds)

            culture_metrics.append({
                "culture": culture,
                "samples": len(indices),
                "accuracy": c_acc,
                "macro_f1": c_f1,
            })

            print(f"  {culture}: Macro F1={c_f1:.4f}, Accuracy={c_acc:.4f} ({len(indices)} samples)")

        culture_metrics_df = pd.DataFrame(culture_metrics)
        culture_metrics_df.to_csv(os.path.join(analysis_dir, "per_culture_metrics.csv"), index=False)

        # Cross-cultural comparison chart
        plt.figure(figsize=(10, 6))
        x = range(len(culture_metrics))
        bars = plt.bar(x, [m["macro_f1"] for m in culture_metrics], color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
        plt.xticks(x, [m["culture"] for m in culture_metrics])
        plt.ylabel("Macro F1")
        plt.title("Cross-Cultural Performance Comparison")
        plt.ylim(0, 1)

        for bar, m in zip(bars, culture_metrics):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{m["macro_f1"]:.3f}', ha="center", va="bottom", fontsize=10)

        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, "cross_cultural_comparison.png"), dpi=150)
        plt.close()

        # Task B score
        if len(culture_metrics) >= 3:
            # Map cultures to partitions
            partition_f1s = {}
            for m in culture_metrics:
                if m["culture"] in ["tamil", "malayalam"]:
                    if "Indian" not in partition_f1s:
                        partition_f1s["Indian"] = []
                    partition_f1s["Indian"].append(m["macro_f1"])
                elif m["culture"] == "chinese":
                    partition_f1s["Chinese"] = [m["macro_f1"]]
                elif m["culture"] == "western":
                    partition_f1s["Western"] = [m["macro_f1"]]

            # Average within partitions, then across
            partition_scores = {k: np.mean(v) for k, v in partition_f1s.items()}
            task_b_score = np.mean(list(partition_scores.values()))

            print(f"\n  Task B Score (avg across partitions):")
            for partition, score in partition_scores.items():
                print(f"    {partition}: {score:.4f}")
            print(f"    Final Task B Score: {task_b_score:.4f}")

    # ========================================================================
    # Error Analysis
    # ========================================================================
    errors = []
    for i in range(len(all_labels)):
        if all_labels[i] != all_preds[i]:
            errors.append({
                "image_id": df.iloc[i].get("image_id", f"sample_{i}"),
                "culture": df.iloc[i].get("culture", "unknown"),
                "transcription": df.iloc[i].get("transcription", ""),
                "true_label": ID2LABEL[all_labels[i]],
                "predicted_label": ID2LABEL[all_preds[i]],
                "confidence": float(max(all_probs[i])),
            })

    if errors:
        errors_df = pd.DataFrame(errors)
        errors_df = errors_df.sort_values("confidence", ascending=False)
        errors_df.to_csv(os.path.join(analysis_dir, "misclassified_samples.csv"), index=False)
        print(f"\nMisclassified samples: {len(errors)} ({len(errors)/len(df)*100:.1f}%)")
        print(f"Saved to: {os.path.join(analysis_dir, 'misclassified_samples.csv')}")

    # Save summary
    summary = {
        "model_dir": model_dir,
        "split": split_name,
        "total_samples": len(df),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total_errors": len(errors),
    }
    with open(os.path.join(analysis_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAnalysis complete! Results saved to: {analysis_dir}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze model performance")
    parser.add_argument("--model", type=str, required=True, help="Path to saved model directory")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--split", type=str, default="dev", help="Split name (train/dev/test)")

    args = parser.parse_args()
    analyze_model(args.model, args.data_dir, args.output, args.split)
