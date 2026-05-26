"""
Inference and Submission Generation for Cross-Cultural Misogynistic Meme Detection
CC-MMD Grand Challenge @ ICMI 2026
"""

import os
import json
import argparse
import zipfile
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import CLIPProcessor, AutoTokenizer, AutoImageProcessor
from tqdm import tqdm

from data_utils import load_all_data, MemeDataset, ID2LABEL, NUM_LABELS
from models import build_model


def build_processors_from_config(config: dict):
    """Build tokenizer and image processor from saved config."""
    model_type = config["model_type"]

    if model_type == "clip":
        processor = CLIPProcessor.from_pretrained(config["model_name"])
        return processor.tokenizer, processor.image_processor
    elif model_type == "separate":
        tokenizer = AutoTokenizer.from_pretrained(config["text_model"])
        image_processor = AutoImageProcessor.from_pretrained(
            config.get("vision_model", "openai/clip-vit-large-patch14"))
        return tokenizer, image_processor
    elif model_type == "text_only":
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        dummy_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        return tokenizer, dummy_proc.image_processor
    elif model_type == "image_only":
        image_processor = AutoImageProcessor.from_pretrained(config["model_name"])
        dummy_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        return dummy_proc.tokenizer, image_processor
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def predict(model_dir: str, test_dir: str, output_dir: str, task: str = "B", batch_size: int = 16):
    """
    Generate predictions for test data.

    Args:
        model_dir: Path to saved model directory (with config.json and best_model/)
        test_dir: Root data directory
        output_dir: Directory to save predictions
        task: 'A' or 'B'
        batch_size: Batch size for inference
    """
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load config
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    print(f"Model type: {config['model_type']}")
    print(f"Task: {task}")

    # Build model and load weights
    model = build_model(config)
    weights_path = os.path.join(model_dir, "best_model", "model.pt")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        print(f"WARNING: No weights found at {weights_path}")
    model.to(device)
    model.eval()

    # Build processors
    tokenizer, image_processor = build_processors_from_config(config)

    # Load test data with task-appropriate culture filtering
    task_cultures = {
        "A": ["tamil", "malayalam"],
        "B": ["tamil", "malayalam", "chinese", "western"],
    }
    cultures = task_cultures.get(task, config.get("cultures"))
    print(f"\nLoading test data (cultures: {cultures})...")
    test_df = load_all_data(
        test_dir, split="test",
        cultures=cultures,
        task=task,
    )
    print(f"Test samples: {len(test_df)}")

    # Create dataset (no labels)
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

    print("Generating predictions...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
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

    # Map predictions to labels
    pred_labels = [ID2LABEL[p] for p in all_preds]
    pred_ids = [int(p) for p in all_preds]

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create submission file
    submission_df = pd.DataFrame({
        "image_id": test_df["image_id"].tolist(),
        "label": pred_ids,
    })

    csv_path = os.path.join(output_dir, f"submission_task{task}_{timestamp}.csv")
    submission_df.to_csv(csv_path, index=False)
    print(f"Submission CSV saved: {csv_path}")

    # Create zip file
    zip_path = os.path.join(output_dir, f"submission_task{task}_{timestamp}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, os.path.basename(csv_path))
    print(f"Submission ZIP saved: {zip_path}")

    # Save detailed predictions with probabilities
    detailed_df = pd.DataFrame({
        "image_id": test_df["image_id"].tolist(),
        "culture": test_df["culture"].tolist(),
        "predicted_label": pred_labels,
        "predicted_id": pred_ids,
    })

    for i in range(NUM_LABELS):
        label_name = ID2LABEL[i]
        detailed_df[f"prob_{label_name}"] = [p[i] for p in all_probs]

    detailed_path = os.path.join(output_dir, f"predictions_detailed_{timestamp}.csv")
    detailed_df.to_csv(detailed_path, index=False)
    print(f"Detailed predictions saved: {detailed_path}")

    # Print prediction distribution
    print("\nPrediction Distribution:")
    pred_counts = pd.Series(pred_labels).value_counts()
    for label, count in pred_counts.items():
        pct = count / len(pred_labels) * 100
        print(f"  {label}: {count} ({pct:.1f}%)")

    # Per-culture distribution
    if "culture" in test_df.columns:
        print("\nPer-culture predictions:")
        for culture in test_df["culture"].unique():
            mask = test_df["culture"] == culture
            culture_preds = [pred_labels[i] for i, m in enumerate(mask) if m]
            culture_counts = pd.Series(culture_preds).value_counts()
            print(f"  {culture}:")
            for label, count in culture_counts.items():
                pct = count / len(culture_preds) * 100
                print(f"    {label}: {count} ({pct:.1f}%)")

    print(f"\nSubmission files ready in: {output_dir}")
    return submission_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate predictions for CC-MMD")
    parser.add_argument("--model", type=str, required=True, help="Path to saved model directory")
    parser.add_argument("--test_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--output", type=str, default="outputs/predictions", help="Output directory")
    parser.add_argument("--task", type=str, default="B", choices=["A", "B"], help="Task A or B")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")

    args = parser.parse_args()
    predict(args.model, args.test_dir, args.output, args.task, args.batch_size)
