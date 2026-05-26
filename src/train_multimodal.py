"""
Multimodal Training for Cross-Cultural Misogynistic Meme Detection
CC-MMD Grand Challenge @ ICMI 2026

Supports CLIP-based and separate-encoder architectures.

Features:
- Focal Loss for class imbalance
- WeightedRandomSampler for balanced batches
- Early stopping with patience on Macro F1
- Gradient accumulation
- Learning rate warmup
- Training curves visualization
"""

import os
import sys
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from transformers import (
    CLIPProcessor,
    AutoTokenizer,
    AutoImageProcessor,
    get_linear_schedule_with_warmup,
    set_seed,
)
from sklearn.metrics import classification_report, f1_score, accuracy_score
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import (
    load_all_data,
    get_class_weights,
    get_sample_weights,
    MemeDataset,
    NUM_LABELS,
    ID2LABEL,
    LABEL2ID,
    analyze_data_distribution,
)
from models import build_model


# ============================================================================
# FOCAL LOSS
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ============================================================================
# PROCESSOR BUILDER
# ============================================================================

def build_processors(config: dict):
    """Build tokenizer and image processor based on model type."""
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
        # Use a dummy CLIP image processor (images will be ignored by the model)
        dummy_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        return tokenizer, dummy_proc.image_processor
    elif model_type == "image_only":
        image_processor = AutoImageProcessor.from_pretrained(config["model_name"])
        # Use a dummy CLIP tokenizer (text will be ignored by the model)
        dummy_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        return dummy_proc.tokenizer, image_processor
    else:
        raise ValueError(f"Unknown model_type for processors: {model_type}")


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scheduler=None,
    gradient_accumulation_steps: int = 1,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = outputs["logits"]

        loss = criterion(logits, labels)
        loss = loss / gradient_accumulation_steps
        loss.backward()

        total_loss += loss.item() * gradient_accumulation_steps

        if (step + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

    # Handle remaining gradients
    if (step + 1) % gradient_accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / len(dataloader)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate model. Returns dict with loss, accuracy, macro_f1, predictions, labels."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs["logits"]

            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro"),
        "weighted_f1": f1_score(all_labels, all_preds, average="weighted"),
        "predictions": all_preds,
        "labels": all_labels,
    }


# ============================================================================
# TRAINING CURVES
# ============================================================================

def plot_training_curves(training_log: list, output_dir: str):
    """Plot training curves (loss and F1)."""
    epochs = [entry["epoch"] for entry in training_log]
    train_losses = [entry["train_loss"] for entry in training_log]
    dev_losses = [entry["dev_loss"] for entry in training_log]
    dev_f1s = [entry["dev_macro_f1"] for entry in training_log]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    ax1.plot(epochs, train_losses, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, dev_losses, label="Dev Loss", marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Dev Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # F1 curve
    ax2.plot(epochs, dev_f1s, label="Dev Macro F1", marker="o", markersize=3, color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.set_title("Dev Macro F1")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close()


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train(config_path: str, data_dir: str):
    """Main training function."""

    # Load config
    with open(config_path, "r") as f:
        config = json.load(f)

    print(f"\n{'='*60}")
    print(f"Training Configuration")
    print(f"{'='*60}")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"{'='*60}\n")

    # Set seed
    set_seed(config.get("seed", 42))

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load data
    print("\nLoading training data...")
    if config.get("use_augmented") and config.get("augmented_path"):
        import pandas as pd
        train_df = pd.read_csv(config["augmented_path"])
        # Resolve image paths for augmented data
        from data_utils import DATASET_INFO
        def resolve_path(row):
            info = DATASET_INFO.get(row['culture'], {})
            subdir = info.get('subdir', row['culture'])
            img_name = str(row['image_id'])
            for ext in ['', '.jpg', '.png', '.jpeg']:
                p = os.path.join(data_dir, subdir, 'train', img_name + ext)
                if os.path.exists(p):
                    return p
            return os.path.join(data_dir, subdir, 'train', img_name + '.jpg')
        train_df['image_path'] = train_df.apply(resolve_path, axis=1)
        train_df['label'] = train_df['label_id'].map({0: 'not_misogynistic', 1: 'misogynistic'})
        print(f"  Loaded {len(train_df)} augmented samples from {config['augmented_path']}")
    else:
        train_df = load_all_data(
            data_dir, split="train",
            cultures=config.get("cultures"),
            task=config.get("task", "A"),
            label_col=config.get("label_col", "original_labels"),
        )
    print("\nLoading dev data...")
    dev_df = load_all_data(
        data_dir, split="dev",
        cultures=config.get("cultures"),
        task=config.get("task", "A"),
        label_col=config.get("label_col", "original_labels"),
    )

    analyze_data_distribution(train_df, "Train")
    analyze_data_distribution(dev_df, "Dev")

    # Build model and processors
    print(f"\nBuilding model: {config.get('model_name', config.get('vision_model', 'unknown'))}")
    model = build_model(config)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    tokenizer, image_processor = build_processors(config)

    # Create datasets
    train_dataset = MemeDataset(
        image_paths=train_df["image_path"].tolist(),
        transcriptions=train_df["transcription"].tolist(),
        labels=train_df["label_id"].tolist(),
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=config.get("max_length", 77),
    )

    dev_dataset = MemeDataset(
        image_paths=dev_df["image_path"].tolist(),
        transcriptions=dev_df["transcription"].tolist(),
        labels=dev_df["label_id"].tolist(),
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=config.get("max_length", 77),
    )

    # WeightedRandomSampler for balanced batches
    sample_weights = get_sample_weights(train_df)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config["batch_size"] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Focal Loss with class weights
    class_weights = get_class_weights(train_df).to(device)
    criterion = FocalLoss(gamma=config.get("focal_gamma", 2.0), weight=class_weights)

    # Optimizer with weight decay
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
    )

    # Gradient accumulation
    gradient_accumulation_steps = config.get("gradient_accumulation_steps", 1)
    if gradient_accumulation_steps > 1:
        effective_batch = config["batch_size"] * gradient_accumulation_steps
        print(f"Gradient accumulation: {gradient_accumulation_steps} steps (effective batch={effective_batch})")

    # Learning rate scheduler with warmup
    warmup_ratio = config.get("warmup_ratio", 0.0)
    total_steps = (len(train_loader) // gradient_accumulation_steps) * config["epochs"]
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = None
    if warmup_ratio > 0:
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        print(f"Linear scheduler: {warmup_steps} warmup steps / {total_steps} total steps")

    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_basename = config.get("model_name", config.get("vision_model", "model")).split("/")[-1]
    output_dir = config.get("output_dir", f"outputs/models/{model_basename}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Training loop with early stopping
    best_f1 = 0
    patience_counter = 0
    training_log = []

    print(f"\nStarting training for {config['epochs']} epochs...")
    print(f"Early stopping patience: {config.get('patience', 7)}")

    for epoch in range(config["epochs"]):
        print(f"\n{'='*40}")
        print(f"Epoch {epoch + 1}/{config['epochs']}")
        print(f"{'='*40}")

        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            scheduler, gradient_accumulation_steps,
        )
        print(f"Train Loss: {train_loss:.4f}")

        # Evaluate
        dev_metrics = evaluate(model, dev_loader, criterion, device)

        print(f"Dev Loss: {dev_metrics['loss']:.4f}")
        print(f"Dev Accuracy: {dev_metrics['accuracy']:.4f}")
        print(f"Dev Macro F1: {dev_metrics['macro_f1']:.4f}")

        # Log
        training_log.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_weighted_f1": dev_metrics["weighted_f1"],
        })

        # Check for improvement
        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            patience_counter = 0

            # Save best model
            print(f"New best Macro F1: {dev_metrics['macro_f1']:.4f} - Saving model...")

            best_model_dir = os.path.join(output_dir, "best_model")
            os.makedirs(best_model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(best_model_dir, "model.pt"))

            # Save classification report
            target_names = [ID2LABEL[i] for i in range(NUM_LABELS)]
            report = classification_report(
                dev_metrics["labels"], dev_metrics["predictions"],
                target_names=target_names, digits=4,
            )

            with open(os.path.join(output_dir, "best_classification_report.txt"), "w") as f:
                f.write(f"Epoch: {epoch + 1}\n")
                f.write(f"Macro F1: {dev_metrics['macro_f1']:.4f}\n")
                f.write(f"Accuracy: {dev_metrics['accuracy']:.4f}\n\n")
                f.write(report)

            print(f"\nClassification Report:\n{report}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{config.get('patience', 7)}")

            if patience_counter >= config.get("patience", 7):
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                break

    # Save training log
    with open(os.path.join(output_dir, "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2)

    # Save config used
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Save training curves
    if len(training_log) > 1:
        plot_training_curves(training_log, output_dir)

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Macro F1: {best_f1:.4f}")
    print(f"Model saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multimodal meme classifier")
    parser.add_argument("--config", type=str, required=True, help="Path to config JSON")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")

    args = parser.parse_args()
    train(args.config, args.data_dir)
