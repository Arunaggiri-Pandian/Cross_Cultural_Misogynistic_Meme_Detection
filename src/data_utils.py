"""
Data utilities for Cross-Cultural Misogynistic Meme Detection
CC-MMD Grand Challenge @ ICMI 2026

- Data loading from CSV + image files
- Label mapping (binary: misogynistic / not_misogynistic)
- Multimodal PyTorch Dataset classes (MemeDataset, VLMMemeDataset)
- Per-culture data analysis
"""

import os
import argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import Dict, List, Tuple, Optional


# ============================================================================
# LABEL MAPPING - Binary Misogyny Detection
# ============================================================================
LABEL2ID = {
    "not_misogynistic": 0,
    "misogynistic": 1,
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}

NUM_LABELS = len(LABEL2ID)


# ============================================================================
# DATASET METADATA
# ============================================================================
CULTURES = ["tamil", "malayalam", "chinese", "western"]

DATASET_INFO = {
    "tamil":     {"language": "Tamil",     "culture": "Indian",  "source": "MDMD", "subdir": "indian/tamil"},
    "malayalam": {"language": "Malayalam",  "culture": "Indian",  "source": "MDMD", "subdir": "indian/malayalam"},
    "chinese":   {"language": "Chinese",   "culture": "Chinese", "source": "CMMD", "subdir": "chinese"},
    "western":   {"language": "English",   "culture": "Western", "source": "MAMI", "subdir": "western"},
}

# Actual CSV column mappings (discovered from sample data):
# Tamil/Malayalam:  image_id, transcriptions, original_labels, irish_labels, chinese_labels
# Chinese:          image_id, labels, transcriptions, original_labels, indian_labels, irish_labels
# Western:          image_id, labels, transcriptions, original_labels, indian_labels, chinese_labels
#
# Cross-cultural label column mapping:
#   original_labels = annotators from the meme's own culture
#   irish_labels    = Irish/Western annotators' perspective
#   indian_labels   = Indian annotators' perspective
#   chinese_labels  = Chinese annotators' perspective
#
# Label values: "misogyny" / "not-misogyny" (text, NOT numeric 0/1)
TEXT_LABEL2ID = {
    "misogyny": 1,
    "Misogyny": 1,
    "not-misogyny": 0,
    "Not-Misogyny": 0,
    "not_misogynistic": 0,
    "misogynistic": 1,
}

# Cultural partition mapping for evaluation
CULTURE_PARTITIONS = {
    "Indian":  ["tamil", "malayalam"],
    "Chinese": ["chinese"],
    "Western": ["western"],
}


def get_label_mapping() -> Tuple[Dict[str, int], Dict[int, str]]:
    """Return label mappings."""
    return LABEL2ID, ID2LABEL


# ============================================================================
# DATA LOADING
# ============================================================================

def load_culture_data(
    data_dir: str,
    culture: str,
    split: str = "train",
    label_col: str = "original_labels",
    keep_unlabeled: bool = False,
) -> pd.DataFrame:
    """
    Load data for a single culture.

    Args:
        data_dir: Root data directory
        culture: One of 'tamil', 'malayalam', 'chinese', 'western'
        split: 'train', 'dev', or 'test'
        label_col: Label column to use ('original_culture', 'target_culture1', 'target_culture2')

    Returns:
        DataFrame with columns: image_id, transcription, label, label_id, culture, image_path
    """
    if culture not in DATASET_INFO:
        raise ValueError(f"Unknown culture: {culture}. Must be one of {CULTURES}")

    info = DATASET_INFO[culture]
    culture_dir = os.path.join(data_dir, info["subdir"])

    # Find the CSV file for this split
    # Actual structure: {culture_dir}/{split}/{split}.csv (e.g., tamil/train/train.csv)
    candidates = [
        os.path.join(culture_dir, split, f"{split}.csv"),       # train/train.csv
        os.path.join(culture_dir, f"{split}.csv"),               # train.csv
        os.path.join(culture_dir, split, f"{culture}_{split}.csv"),
        os.path.join(culture_dir, f"{culture}_{split}.csv"),
    ]
    csv_path = None
    for candidate in candidates:
        if os.path.exists(candidate):
            csv_path = candidate
            break

    if csv_path is None:
        print(f"WARNING: No {split} CSV found for {culture} in {culture_dir}")
        print(f"  Searched: {candidates}")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)

    # Standardize column names across datasets
    # Tamil/Malayalam: image_id, transcriptions, original_labels, irish_labels, chinese_labels
    # Chinese/Western: image_id, labels, transcriptions, original_labels, indian_labels, ...
    rename_map = {}
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower in ("image_id",):
            rename_map[col] = "image_id"
        elif col_lower in ("transcriptions", "transcription", "text", "ocr"):
            rename_map[col] = "transcription"
        elif col_lower in ("original_labels", "original_label"):
            rename_map[col] = "original_labels"
        elif col_lower in ("irish_labels", "irish_label"):
            rename_map[col] = "irish_labels"  # Western/Irish annotators
        elif col_lower in ("indian_labels", "indian_label"):
            rename_map[col] = "indian_labels"
        elif col_lower in ("chinese_labels", "chinese_label"):
            rename_map[col] = "chinese_labels"
        elif col_lower in ("labels", "label"):
            rename_map[col] = "labels"  # Redundant label column in some datasets
    df = df.rename(columns=rename_map)

    # Map text labels to numeric IDs
    # The label_col arg maps to: "original_labels", "irish_labels", "indian_labels", "chinese_labels"
    if label_col in df.columns:
        df["label_id"] = df[label_col].map(TEXT_LABEL2ID)
        df["label"] = df["label_id"].map(ID2LABEL)

        n_unmapped = df["label_id"].isna().sum()
        if keep_unlabeled or split == "test":
            # Test set: keep rows with empty/missing labels (no ground truth)
            if n_unmapped > 0:
                print(f"  Kept {n_unmapped} unlabeled rows in {culture}/{split} (test mode)")
        else:
            # Train/dev: drop rows with unmapped/NaN labels (e.g., empty trailing rows)
            n_before = len(df)
            df = df.dropna(subset=["label_id"]).reset_index(drop=True)
            n_dropped = n_before - len(df)
            if n_dropped > 0:
                print(f"  Dropped {n_dropped} rows with unmapped labels in {culture}/{split}")

        # Cast label_id to int where available
        if df["label_id"].notna().any():
            df["label_id"] = df["label_id"].where(df["label_id"].isna(), df["label_id"].astype(int))
    else:
        # Label column doesn't exist at all
        df["label"] = None
        df["label_id"] = None

    # Add metadata columns
    df["culture"] = culture
    df["language"] = info["language"]

    # Resolve image paths
    # Images are in the same directory as the CSV: {culture_dir}/{split}/{image_id}.jpg
    csv_parent = os.path.dirname(csv_path)
    # Also check for an 'images' subdirectory
    images_dir = os.path.join(csv_parent, "images")
    if not os.path.exists(images_dir):
        images_dir = csv_parent  # Images are alongside the CSV

    def resolve_image_path(image_id):
        img_name = str(image_id)
        # Try with and without .jpg extension
        for ext in ["", ".jpg", ".png", ".jpeg"]:
            candidate = os.path.join(images_dir, img_name + ext)
            if os.path.exists(candidate):
                return candidate
        # Fallback: just construct the path
        return os.path.join(images_dir, img_name + ".jpg")

    df["image_path"] = df["image_id"].apply(resolve_image_path)

    return df


def load_all_data(
    data_dir: str,
    split: str = "train",
    cultures: Optional[List[str]] = None,
    task: str = "A",
    label_col: str = "original_labels"
) -> pd.DataFrame:
    """
    Load and merge data from all specified cultures.

    Args:
        data_dir: Root data directory
        split: 'train', 'dev', or 'test'
        cultures: List of cultures to load (default: all)
        task: 'A' (original_culture label) or 'B' (cross-cultural labels)
        label_col: Which label column to use ('original_labels', 'irish_labels',
                   'chinese_labels', 'indian_labels')

    Returns:
        Merged DataFrame with all cultures
    """
    if cultures is None:
        cultures = CULTURES

    # Map of which cultures have which cross-cultural label columns
    # A culture doesn't have its own perspective as a cross-cultural column
    CULTURE_LABEL_AVAILABILITY = {
        "tamil": ["original_labels", "irish_labels", "chinese_labels"],
        "malayalam": ["original_labels", "irish_labels", "chinese_labels"],
        "chinese": ["original_labels", "indian_labels", "irish_labels"],
        "western": ["original_labels", "indian_labels", "chinese_labels"],
    }

    all_dfs = []
    for culture in cultures:
        # Skip cultures that don't have the requested label column
        available = CULTURE_LABEL_AVAILABILITY.get(culture, ["original_labels"])
        if label_col not in available:
            print(f"  Skipping {culture} (no {label_col} column)")
            continue
        df = load_culture_data(data_dir, culture, split, label_col)
        if len(df) > 0:
            all_dfs.append(df)
            print(f"  Loaded {len(df)} samples from {culture} ({split}, label={label_col})")

    if not all_dfs:
        print(f"WARNING: No data loaded for {split}")
        return pd.DataFrame()

    merged = pd.concat(all_dfs, ignore_index=True)
    print(f"  Total: {len(merged)} samples for {split}")

    return merged


# ============================================================================
# CLASS WEIGHTS
# ============================================================================

def get_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """
    Calculate class weights for imbalanced data.
    Uses inverse frequency weighting.
    """
    label_counts = df["label_id"].value_counts().sort_index()
    total = len(df)

    weights = []
    for i in range(NUM_LABELS):
        count = label_counts.get(i, 1)
        weight = total / (NUM_LABELS * count)
        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float32)


def get_sample_weights(df: pd.DataFrame) -> List[float]:
    """
    Get per-sample weights for WeightedRandomSampler.
    """
    class_weights = get_class_weights(df)
    sample_weights = [class_weights[int(label_id)].item() for label_id in df["label_id"]]
    return sample_weights


# ============================================================================
# MULTIMODAL DATASETS
# ============================================================================

class MemeDataset(Dataset):
    """
    Multimodal Dataset for meme classification (CLIP / separate encoders).
    Returns image pixel values + tokenized text + optional labels.
    """

    def __init__(
        self,
        image_paths: List[str],
        transcriptions: List[str],
        labels: Optional[List[int]],
        tokenizer,
        image_processor,
        max_length: int = 77,
    ):
        self.image_paths = image_paths
        self.transcriptions = transcriptions
        self.labels = labels
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Load and process image
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Fallback: create blank image if file is corrupted
            print(f"WARNING: Failed to load image {img_path}: {e}")
            image = Image.new("RGB", (224, 224), (128, 128, 128))

        pixel_values = self.image_processor(
            images=image, return_tensors="pt"
        )["pixel_values"].squeeze(0)

        # Tokenize text (OCR transcription)
        text = str(self.transcriptions[idx]) if pd.notna(self.transcriptions[idx]) else ""
        text_encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        item = {
            "pixel_values": pixel_values,
            "input_ids": text_encoding["input_ids"].squeeze(0),
            "attention_mask": text_encoding["attention_mask"].squeeze(0),
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item


class VLMMemeDataset(Dataset):
    """
    Dataset for VLM fine-tuning (Qwen2-VL, InternVL2) with instruction format.
    Formats each meme as a conversation with image + OCR text.
    """

    SYSTEM_PROMPT = (
        "You are an expert in analyzing internet memes for misogynistic content. "
        "Determine if the given meme is misogynistic (contains hatred, contempt, "
        "prejudice, or discrimination against women). "
        "Respond with ONLY: misogynistic or not_misogynistic"
    )

    USER_TEMPLATE = "Meme OCR text: {transcription}\n\nClassification:"

    def __init__(
        self,
        image_paths: List[str],
        transcriptions: List[str],
        labels: Optional[List[int]],
        processor,
        max_length: int = 1024,
        is_train: bool = True,
    ):
        self.image_paths = image_paths
        self.transcriptions = transcriptions
        self.labels = labels
        self.processor = processor
        self.max_length = max_length
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"WARNING: Failed to load image {img_path}: {e}")
            image = Image.new("RGB", (224, 224), (128, 128, 128))

        text = str(self.transcriptions[idx]) if pd.notna(self.transcriptions[idx]) else ""
        user_text = self.USER_TEMPLATE.format(transcription=text)

        # Build conversation messages
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": user_text}
            ]}
        ]

        if self.is_train and self.labels is not None:
            label_text = ID2LABEL[self.labels[idx]]
            messages.append({"role": "assistant", "content": label_text})

        return {
            "messages": messages,
            "image": image,
            "image_path": img_path,
        }


# ============================================================================
# DATA ANALYSIS
# ============================================================================

def analyze_data_distribution(df: pd.DataFrame, split_name: str = "data"):
    """Print label distribution analysis, overall and per-culture."""
    print(f"\n{'='*60}")
    print(f"Data Distribution Analysis: {split_name}")
    print(f"{'='*60}")
    print(f"Total samples: {len(df)}")

    if "label" in df.columns and df["label"].notna().any():
        # Overall distribution
        print("\nOverall label distribution:")
        label_counts = df["label"].value_counts()
        for label, count in label_counts.items():
            pct = count / len(df) * 100
            print(f"  {label}: {count} ({pct:.1f}%)")

        if len(label_counts) == 2:
            majority = label_counts.iloc[0]
            minority = label_counts.iloc[1]
            print(f"  Imbalance ratio: {majority/minority:.2f}x")

        # Per-culture distribution
        if "culture" in df.columns:
            print("\nPer-culture distribution:")
            for culture in df["culture"].unique():
                culture_df = df[df["culture"] == culture]
                culture_counts = culture_df["label"].value_counts()
                print(f"\n  {culture} ({len(culture_df)} samples):")
                for label, count in culture_counts.items():
                    pct = count / len(culture_df) * 100
                    print(f"    {label}: {count} ({pct:.1f}%)")

    # Text statistics
    if "transcription" in df.columns:
        texts = df["transcription"].dropna().astype(str)
        lengths = texts.str.len()
        word_counts = texts.str.split().str.len()
        print(f"\nText statistics:")
        print(f"  Mean length: {lengths.mean():.0f} chars ({word_counts.mean():.0f} words)")
        print(f"  Median length: {lengths.median():.0f} chars")
        print(f"  Empty/NaN transcriptions: {df['transcription'].isna().sum()}")

    # Image statistics
    if "image_path" in df.columns:
        existing = df["image_path"].apply(os.path.exists).sum()
        missing = len(df) - existing
        print(f"\nImage statistics:")
        print(f"  Found: {existing}")
        print(f"  Missing: {missing}")

    print(f"{'='*60}\n")


# ============================================================================
# MAIN (for standalone data analysis)
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze CC-MMD dataset")
    parser.add_argument("--data_dir", type=str, required=True, help="Root data directory")
    parser.add_argument("--cultures", nargs="+", default=None, help="Cultures to analyze")

    args = parser.parse_args()

    print("CC-MMD Dataset Analysis")
    print("=" * 60)

    for split in ["train", "dev", "test"]:
        try:
            df = load_all_data(args.data_dir, split=split, cultures=args.cultures)
            if len(df) > 0:
                analyze_data_distribution(df, split_name=f"{split} set")
        except Exception as e:
            print(f"Could not load {split}: {e}")
