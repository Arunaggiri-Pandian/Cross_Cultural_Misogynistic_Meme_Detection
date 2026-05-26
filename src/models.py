"""
Model architectures for Cross-Cultural Misogynistic Meme Detection
CC-MMD Grand Challenge @ ICMI 2026

Supports:
  1. CLIPClassifier - CLIP-based classification (joint image+text encoding)
  2. SeparateEncoderClassifier - Separate vision + text encoders with fusion
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPVisionModel, AutoModel


class CLIPClassifier(nn.Module):
    """
    CLIP-based classifier for meme classification.
    Takes CLIP pooled image+text embeddings, concatenates them,
    and passes through a classification MLP head.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        num_labels: int = 2,
        dropout: float = 0.1,
        freeze_clip: bool = False,
    ):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        hidden_size = self.clip.config.projection_dim  # 512 or 768

        if freeze_clip:
            for param in self.clip.parameters():
                param.requires_grad = False

        # Classification head: concat(image_embed, text_embed) -> MLP -> logits
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(self, pixel_values, input_ids, attention_mask, **kwargs):
        clip_outputs = self.clip(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Concatenate image and text embeddings
        image_embeds = clip_outputs.image_embeds       # [B, projection_dim]
        text_embeds = clip_outputs.text_embeds          # [B, projection_dim]
        combined = torch.cat([image_embeds, text_embeds], dim=-1)  # [B, 2*projection_dim]

        logits = self.classifier(combined)

        return {"logits": logits}


class SeparateEncoderClassifier(nn.Module):
    """
    Separate vision + text encoders with configurable fusion.
    Vision: CLIP ViT (or standalone ViT)
    Text: XLM-RoBERTa-large (multilingual) or any AutoModel
    Fusion: 'concat' (default) or 'cross_attention'
    """

    def __init__(
        self,
        vision_model_name: str = "openai/clip-vit-large-patch14",
        text_model_name: str = "FacebookAI/xlm-roberta-large",
        num_labels: int = 2,
        fusion: str = "concat",
        dropout: float = 0.1,
    ):
        super().__init__()

        self.vision_encoder = CLIPVisionModel.from_pretrained(vision_model_name)
        self.text_encoder = AutoModel.from_pretrained(text_model_name)

        vision_dim = self.vision_encoder.config.hidden_size   # e.g. 1024
        text_dim = self.text_encoder.config.hidden_size        # e.g. 1024

        self.fusion_type = fusion

        if fusion == "concat":
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(vision_dim + text_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, num_labels),
            )
        elif fusion == "cross_attention":
            self.vision_proj = nn.Linear(vision_dim, text_dim)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=text_dim, num_heads=8,
                dropout=dropout, batch_first=True,
            )
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(text_dim, num_labels),
            )
        else:
            raise ValueError(f"Unknown fusion type: {fusion}. Use 'concat' or 'cross_attention'")

    def forward(self, pixel_values, input_ids, attention_mask, **kwargs):
        # Vision encoding
        vision_out = self.vision_encoder(pixel_values=pixel_values)
        image_features = vision_out.pooler_output  # [B, vision_dim]

        # Text encoding
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_out.pooler_output  # [B, text_dim]

        if self.fusion_type == "concat":
            combined = torch.cat([image_features, text_features], dim=-1)
            logits = self.classifier(combined)
        elif self.fusion_type == "cross_attention":
            # Project vision to text dimension, use as K/V
            vision_proj = self.vision_proj(image_features).unsqueeze(1)  # [B, 1, text_dim]
            text_query = text_features.unsqueeze(1)                       # [B, 1, text_dim]
            attn_out, _ = self.cross_attn(text_query, vision_proj, vision_proj)
            logits = self.classifier(attn_out.squeeze(1))

        return {"logits": logits}


class TextOnlyClassifier(nn.Module):
    """Text-only classifier for ablation study (no image input)."""

    def __init__(self, model_name="google/muril-base-cased", num_labels=2, dropout=0.1):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.text_encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )

    def forward(self, input_ids, attention_mask, pixel_values=None, **kwargs):
        # pixel_values is ignored (accepted for API compatibility)
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_out.pooler_output
        logits = self.classifier(text_features)
        return {"logits": logits}


class ImageOnlyClassifier(nn.Module):
    """Image-only classifier for ablation study (no text input)."""

    def __init__(self, model_name="openai/clip-vit-large-patch14", num_labels=2, dropout=0.1):
        super().__init__()
        self.vision_encoder = CLIPVisionModel.from_pretrained(model_name)
        hidden_size = self.vision_encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )

    def forward(self, pixel_values, input_ids=None, attention_mask=None, **kwargs):
        # input_ids/attention_mask are ignored (accepted for API compatibility)
        vision_out = self.vision_encoder(pixel_values=pixel_values)
        image_features = vision_out.pooler_output
        logits = self.classifier(image_features)
        return {"logits": logits}


def build_model(config: dict) -> nn.Module:
    """
    Factory function to create model based on config.
    Supports: 'clip', 'separate', 'text_only', 'image_only'
    """
    from data_utils import NUM_LABELS

    model_type = config["model_type"]

    if model_type == "clip":
        return CLIPClassifier(
            model_name=config["model_name"],
            num_labels=NUM_LABELS,
            dropout=config.get("dropout", 0.1),
            freeze_clip=config.get("freeze_clip", False),
        )
    elif model_type == "separate":
        return SeparateEncoderClassifier(
            vision_model_name=config.get("vision_model", config.get("model_name")),
            text_model_name=config["text_model"],
            num_labels=NUM_LABELS,
            fusion=config.get("fusion", "concat"),
            dropout=config.get("dropout", 0.1),
        )
    elif model_type == "text_only":
        return TextOnlyClassifier(
            model_name=config["model_name"],
            num_labels=NUM_LABELS,
            dropout=config.get("dropout", 0.1),
        )
    elif model_type == "image_only":
        return ImageOnlyClassifier(
            model_name=config["model_name"],
            num_labels=NUM_LABELS,
            dropout=config.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
