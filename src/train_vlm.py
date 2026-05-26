"""
VLM Fine-tuning for Cross-Cultural Misogynistic Meme Detection
CC-MMD Grand Challenge @ ICMI 2026

Supports PaliGemma 2 with LoRA fine-tuning.

Features:
- LoRA for memory-efficient fine-tuning
- bf16 mixed precision (optimized for H100)
- Generative evaluation with label parsing
- Early stopping on Macro F1
- FocalLoss-weighted training
"""

import os
import sys
import json
import argparse
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    PaliGemmaForConditionalGeneration,
    PaliGemmaProcessor,
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
    set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from sklearn.metrics import f1_score, accuracy_score, classification_report
from tqdm import tqdm
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import (
    load_all_data,
    LABEL2ID,
    ID2LABEL,
    NUM_LABELS,
    analyze_data_distribution,
)


# ============================================================================
# PALIGEMMA DATASET
# ============================================================================

class PaliGemmaMemeDataset(Dataset):
    """Dataset for PaliGemma fine-tuning on meme classification."""

    PROMPT = "Is this meme misogynistic? Answer: "

    def __init__(self, image_paths, transcriptions, labels, processor,
                 max_length=512, is_train=True):
        self.image_paths = image_paths
        self.transcriptions = transcriptions
        self.labels = labels
        self.processor = processor
        self.max_length = max_length
        self.is_train = is_train

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        try:
            image = Image.open(self.image_paths[idx]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (128, 128, 128))

        # Build prompt with OCR text
        text = str(self.transcriptions[idx]) if pd.notna(self.transcriptions[idx]) else ""
        prompt = f"Meme text: {text}\n{self.PROMPT}"

        if self.is_train and self.labels is not None:
            label_text = ID2LABEL[self.labels[idx]]
            # For training: prompt + answer
            full_text = prompt + label_text
            inputs = self.processor(
                text=full_text, images=image,
                return_tensors="pt", padding="max_length",
                max_length=self.max_length, truncation=True,
            )
            # Create labels: mask the prompt tokens, only compute loss on answer
            input_ids = inputs["input_ids"].squeeze(0)
            labels = input_ids.clone()

            # Tokenize just the prompt to find where answer starts
            prompt_inputs = self.processor(
                text=prompt, images=image,
                return_tensors="pt", max_length=self.max_length, truncation=True,
            )
            prompt_len = prompt_inputs["input_ids"].shape[1]
            labels[:prompt_len] = -100  # Mask prompt tokens

            result = {
                "input_ids": input_ids,
                "attention_mask": inputs["attention_mask"].squeeze(0),
                "pixel_values": inputs["pixel_values"].squeeze(0),
                "labels": labels,
                "label_id": torch.tensor(self.labels[idx], dtype=torch.long),
            }
            # PaliGemma requires token_type_ids
            if "token_type_ids" in inputs:
                result["token_type_ids"] = inputs["token_type_ids"].squeeze(0)
            return result
        else:
            # For inference: just the prompt
            inputs = self.processor(
                text=prompt, images=image,
                return_tensors="pt", padding="max_length",
                max_length=self.max_length, truncation=True,
            )
            result = {
                "input_ids": inputs["input_ids"].squeeze(0),
                "attention_mask": inputs["attention_mask"].squeeze(0),
                "pixel_values": inputs["pixel_values"].squeeze(0),
            }
            if "token_type_ids" in inputs:
                result["token_type_ids"] = inputs["token_type_ids"].squeeze(0)
            return result


# ============================================================================
# LABEL PARSING
# ============================================================================

def parse_prediction(text: str) -> int:
    """Parse VLM output text to label ID."""
    text = text.strip().lower()

    if "not_misogynistic" in text or "not misogynistic" in text or "not-misogyny" in text:
        return 0
    if "misogyn" in text:
        return 1

    negative_keywords = ["benign", "harmless", "safe", "not harmful", "no"]
    positive_keywords = ["hateful", "sexist", "harmful", "offensive", "yes"]

    for kw in negative_keywords:
        if kw in text:
            return 0
    for kw in positive_keywords:
        if kw in text:
            return 1

    return 0  # Default


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_epoch(model, dataloader, optimizer, device, scheduler=None,
                gradient_accumulation_steps=1):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
        )
        if "token_type_ids" in batch:
            kwargs["token_type_ids"] = batch["token_type_ids"].to(device)

        outputs = model(**kwargs)

        loss = outputs.loss / gradient_accumulation_steps
        loss.backward()

        total_loss += loss.item() * gradient_accumulation_steps

        if (step + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()

    if (step + 1) % gradient_accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, processor, device):
    """Evaluate by generating predictions and parsing them."""
    model.eval()
    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device)
        label_ids = batch["label_id"]

        # Generate
        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            max_new_tokens=20,
            do_sample=False,
        )
        if "token_type_ids" in batch:
            gen_kwargs["token_type_ids"] = batch["token_type_ids"].to(device)

        generated = model.generate(**gen_kwargs)

        # Decode only the new tokens
        prompt_len = input_ids.shape[1]
        generated_tokens = generated[:, prompt_len:]
        decoded = processor.batch_decode(generated_tokens, skip_special_tokens=True)

        # Parse predictions
        preds = [parse_prediction(text) for text in decoded]
        all_preds.extend(preds)
        all_labels.extend(label_ids.numpy())

    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro"),
        "weighted_f1": f1_score(all_labels, all_preds, average="weighted"),
        "predictions": all_preds,
        "labels": all_labels,
    }


# ============================================================================
# TRAINING CURVES
# ============================================================================

def plot_training_curves(training_log, output_dir):
    """Plot training curves."""
    epochs = [e["epoch"] for e in training_log]
    train_losses = [e["train_loss"] for e in training_log]
    dev_f1s = [e["dev_macro_f1"] for e in training_log]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_losses, marker="o", markersize=3)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Train Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, dev_f1s, marker="o", markersize=3, color="green")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Macro F1"); ax2.set_title("Dev Macro F1")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close()


# ============================================================================
# MAIN
# ============================================================================

def train(config_path: str, data_dir: str):
    """Main VLM training function with LoRA."""

    with open(config_path, "r") as f:
        config = json.load(f)

    print(f"\n{'='*60}")
    print(f"VLM Training Configuration")
    print(f"{'='*60}")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"{'='*60}\n")

    set_seed(config.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    print("\nLoading data...")
    train_df = load_all_data(data_dir, split="train",
                             cultures=config.get("cultures"), task=config.get("task", "A"))
    dev_df = load_all_data(data_dir, split="dev",
                           cultures=config.get("cultures"), task=config.get("task", "A"))

    analyze_data_distribution(train_df, "Train")
    analyze_data_distribution(dev_df, "Dev")

    # Load model + processor
    model_name = config["model_name"]
    print(f"\nLoading VLM: {model_name}")

    bnb_config = None
    if config.get("use_4bit", False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )

    # Try PaliGemma-specific class first, fallback to generic
    try:
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_name, quantization_config=bnb_config,
            torch_dtype=torch.bfloat16 if bnb_config is None else None,
            device_map="auto", trust_remote_code=True,
        )
        processor = PaliGemmaProcessor.from_pretrained(model_name)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, quantization_config=bnb_config,
            torch_dtype=torch.bfloat16 if bnb_config is None else None,
            device_map="auto", trust_remote_code=True,
        )
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    # LoRA
    if config.get("use_4bit", False):
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=config.get("lora_dropout", 0.05),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Datasets
    train_dataset = PaliGemmaMemeDataset(
        image_paths=train_df["image_path"].tolist(),
        transcriptions=train_df["transcription"].tolist(),
        labels=train_df["label_id"].tolist(),
        processor=processor, max_length=config.get("max_length", 512), is_train=True,
    )

    dev_dataset = PaliGemmaMemeDataset(
        image_paths=dev_df["image_path"].tolist(),
        transcriptions=dev_df["transcription"].tolist(),
        labels=dev_df["label_id"].tolist(),
        processor=processor, max_length=config.get("max_length", 512), is_train=True,
    )

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config["batch_size"],
                            shuffle=False, num_workers=4, pin_memory=True)

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
    )

    grad_accum = config.get("gradient_accumulation_steps", 1)
    total_steps = (len(train_loader) // grad_accum) * config["epochs"]
    warmup_steps = int(total_steps * config.get("warmup_ratio", 0.1))

    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_basename = model_name.split("/")[-1]
    output_dir = config.get("output_dir", f"outputs/models/{model_basename}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Training loop
    best_f1 = 0
    patience_counter = 0
    patience = config.get("patience", 5)
    training_log = []

    print(f"\nStarting training for {config['epochs']} epochs...")
    print(f"Early stopping patience: {patience}")

    for epoch in range(config["epochs"]):
        print(f"\n{'='*40}")
        print(f"Epoch {epoch + 1}/{config['epochs']}")
        print(f"{'='*40}")

        train_loss = train_epoch(model, train_loader, optimizer, device, scheduler, grad_accum)
        print(f"Train Loss: {train_loss:.4f}")

        dev_metrics = evaluate(model, dev_loader, processor, device)
        print(f"Dev Accuracy: {dev_metrics['accuracy']:.4f}")
        print(f"Dev Macro F1: {dev_metrics['macro_f1']:.4f}")

        training_log.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_metrics["macro_f1"],
        })

        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            patience_counter = 0

            print(f"New best Macro F1: {best_f1:.4f} - Saving model...")

            best_dir = os.path.join(output_dir, "best_model")
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)

            target_names = [ID2LABEL[i] for i in range(NUM_LABELS)]
            report = classification_report(
                dev_metrics["labels"], dev_metrics["predictions"],
                target_names=target_names, digits=4,
            )
            with open(os.path.join(output_dir, "best_classification_report.txt"), "w") as f:
                f.write(f"Epoch: {epoch + 1}\nMacro F1: {best_f1:.4f}\n\n{report}")
            print(f"\n{report}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

    # Save log + curves
    with open(os.path.join(output_dir, "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2)

    if len(training_log) > 1:
        plot_training_curves(training_log, output_dir)

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Macro F1: {best_f1:.4f}")
    print(f"Model saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune VLM for meme classification")
    parser.add_argument("--config", type=str, required=True, help="Path to config JSON")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")

    args = parser.parse_args()
    train(args.config, args.data_dir)
