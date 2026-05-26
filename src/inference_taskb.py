"""
Task B Cross-Cultural Inference and Submission Assembly
CC-MMD Grand Challenge @ ICMI 2026
Team: CHMOD_777

Loads 4 models (original, irish, chinese, indian perspectives) and assembles
multi-column cross-cultural predictions for Task B submission.
"""

import os
import json
import argparse
import zipfile
from glob import glob

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import load_culture_data, MemeDataset, ID2LABEL, NUM_LABELS
from models import build_model
from inference import build_processors_from_config


TAMIL_N, MAL_N, CHI_N, WEST_N = 356, 200, 340, 1000

# Which perspective columns are needed per culture
TASKB_COLUMNS = {
    "tamil":     ["original_culture", "irish_culture", "chinese_culture"],
    "malayalam": ["original_culture", "irish_culture", "chinese_culture"],
    "chinese":   ["original_culture", "indian_culture", "irish_culture"],
    "english":   ["indian_culture", "chinese_culture"],
}

# Map column name -> which model (label_col) provides it
COLUMN_TO_MODEL = {
    "original_culture": "original_labels",
    "irish_culture":    "irish_labels",
    "chinese_culture":  "chinese_labels",
    "indian_culture":   "indian_labels",
}


def load_model(model_dir, device):
    """Load a trained model and its processors."""
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    model = build_model(config)
    weights_path = os.path.join(model_dir, "best_model", "model.pt")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    tokenizer, image_processor = build_processors_from_config(config)
    return model, tokenizer, image_processor, config


def predict_culture(model, tokenizer, image_processor, config, data_dir, culture, device, batch_size=32):
    """Run inference for a single culture's test set. Returns list of predicted label IDs."""
    df = load_culture_data(data_dir, culture, "test", label_col="original_labels", keep_unlabeled=True)
    if len(df) == 0:
        raise ValueError(f"No test data found for culture: {culture}")

    dataset = MemeDataset(
        image_paths=df["image_path"].tolist(),
        transcriptions=df["transcription"].tolist(),
        labels=None,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=config.get("max_length", 77),
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)["logits"]
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())

    image_ids = df["image_id"].tolist()
    return image_ids, all_preds


def assemble_taskb(model_dirs, data_dir, output_dir, device, batch_size=32):
    """
    Assemble Task B predictions from multiple perspective models.

    Args:
        model_dirs: dict mapping label_col -> model directory path
            e.g. {"original_labels": "outputs/models/...", "irish_labels": "outputs/models/...", ...}
        data_dir: Root data directory
        output_dir: Where to save submission files
        device: torch device
        batch_size: Inference batch size
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load all models
    models = {}
    for label_col, model_dir in model_dirs.items():
        print(f"\nLoading {label_col} model from {model_dir}")
        model, tokenizer, image_processor, config = load_model(model_dir, device)
        models[label_col] = (model, tokenizer, image_processor, config)

    # Culture mapping for data loading
    culture_data_names = {
        "tamil": "tamil",
        "malayalam": "malayalam",
        "chinese": "chinese",
        "english": "western",  # Data folder is "western" but submission folder is "english"
    }

    # Generate predictions per culture per perspective
    culture_predictions = {}  # culture -> {column_name: (image_ids, preds)}

    for culture, columns in TASKB_COLUMNS.items():
        print(f"\n{'='*50}")
        print(f"Processing {culture} test set")
        print(f"  Need columns: {columns}")
        culture_predictions[culture] = {}

        for col in columns:
            label_col = COLUMN_TO_MODEL[col]
            if label_col not in models:
                raise ValueError(f"No model loaded for {label_col} (needed for {culture}/{col})")

            model, tokenizer, image_processor, config = models[label_col]
            data_culture = culture_data_names[culture]
            print(f"  Predicting {col} using {label_col} model on {data_culture} test data...")

            image_ids, preds = predict_culture(
                model, tokenizer, image_processor, config,
                data_dir, data_culture, device, batch_size
            )
            culture_predictions[culture][col] = (image_ids, preds)
            misogyny_pct = sum(preds) / len(preds) * 100
            print(f"    -> {len(preds)} predictions, {misogyny_pct:.1f}% misogynistic")

    # Assemble CSVs
    print(f"\n{'='*50}")
    print("Assembling submission CSVs...")

    zip_dir = os.path.join(output_dir, "taskb_crosscult")
    csv_files = {}

    for culture, columns in TASKB_COLUMNS.items():
        lang_dir = os.path.join(zip_dir, culture)
        os.makedirs(lang_dir, exist_ok=True)

        # Build DataFrame with image_id + all perspective columns
        first_col = columns[0]
        image_ids = culture_predictions[culture][first_col][0]

        data = {"image_id": image_ids}
        for col in columns:
            _, preds = culture_predictions[culture][col]
            data[col] = preds

        df = pd.DataFrame(data)
        csv_name = f"chmod_777_taskb_{culture}.csv"
        csv_path = os.path.join(lang_dir, csv_name)
        df.to_csv(csv_path, index=False)
        csv_files[culture] = csv_path

        # Check if columns differ (cross-cultural variation)
        if len(columns) > 1:
            col_vals = [df[c].tolist() for c in columns]
            all_same = all(col_vals[0] == cv for cv in col_vals[1:])
            if all_same:
                print(f"  WARNING: {culture} - all perspective columns are identical!")
            else:
                diffs = sum(1 for i in range(len(col_vals[0])) if any(col_vals[0][i] != cv[i] for cv in col_vals[1:]))
                print(f"  {culture}: {len(df)} rows, {diffs}/{len(df)} rows have cross-cultural disagreement")
        else:
            print(f"  {culture}: {len(df)} rows")

    # Create chmod_777.zip
    zip_path = os.path.join(output_dir, "taskb_crosscult", "chmod_777.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for culture in TASKB_COLUMNS:
            csv_name = f"chmod_777_taskb_{culture}.csv"
            csv_full = csv_files[culture]
            zf.write(csv_full, f"{culture}/{csv_name}")

    print(f"\nSubmission ZIP: {zip_path}")

    # Verify
    print("\n=== VERIFICATION ===")
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            with zf.open(info.filename) as f:
                df = pd.read_csv(f)
                print(f"  {info.filename} -> cols={list(df.columns)}, rows={len(df)}")

    return zip_path


def find_latest_model(base_dir, pattern):
    """Find the most recently created model directory matching a pattern."""
    candidates = sorted(glob(os.path.join(base_dir, pattern)), key=os.path.getmtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No model found matching {pattern} in {base_dir}")
    return candidates[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble Task B cross-cultural predictions")
    parser.add_argument("--original_model", type=str, required=True, help="Path to original_labels model dir")
    parser.add_argument("--irish_model", type=str, required=True, help="Path to irish_labels model dir")
    parser.add_argument("--chinese_model", type=str, required=True, help="Path to chinese_labels model dir")
    parser.add_argument("--indian_model", type=str, required=True, help="Path to indian_labels model dir")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions/final_submission", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_dirs = {
        "original_labels": args.original_model,
        "irish_labels":    args.irish_model,
        "chinese_labels":  args.chinese_model,
        "indian_labels":   args.indian_model,
    }

    assemble_taskb(model_dirs, args.data_dir, args.output_dir, device, args.batch_size)
