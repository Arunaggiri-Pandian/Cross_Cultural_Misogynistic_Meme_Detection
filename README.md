# Cross-Cultural Misogynistic Meme Detection - CHMOD_777

> System code for **CC-MMD 2026 Grand Challenge @ ICMI 2026**
> **Rank 1 on Tamil** (Macro F1 = 0.858) out of 15 participating teams

A perspective-specific multimodal classification system that identifies misogynistic content in memes across four cultural contexts: Tamil, Malayalam, Chinese, and Western (English). The central finding is that an image-only CLIP ViT-L/14 backbone is competitive with the strongest multimodal configurations on average, while language-specific multimodal fusion (CLIP + MuRIL) still wins on partitions whose language is well covered by the text encoder.

---

## Highlights

| Result | Score |
|---|---|
| **Tamil — Rank 1 / 15 teams** | Macro F1 = **0.858** |
| Malayalam | 0.902 (Rank 7) |
| English | 0.757 (Rank 6) |
| Chinese | 0.795 (Rank 10) |
| Best aggregate dev F1 (image-only CLIP ViT-L/14) | **0.8797** |
| Best Malayalam dev F1 (CLIP + MuRIL fusion) | **0.947** |

---

## Architecture at a glance

```
                    Meme (image + OCR text)
                              |
                              v
                  +---------------------------+
                  |  Shared image-only        |
                  |  backbone:                |
                  |  CLIP ViT-L/14 vision     |
                  |  -> Dropout(0.3)          |
                  |  -> Linear(1024, 256)     |
                  |  -> GELU                  |
                  |  -> Dropout(0.3)          |
                  |  -> Linear(256, 2)        |
                  +---------------------------+
                              |
              +-----------+---+---+-----------+
              |           |       |           |
          Original     Western Chinese      Indian
         (12,362)     (2,967) (11,172)     (10,585)

  Test-time routing:
    Tamil / Malayalam test  ->  {Original, Western, Chinese}
    Chinese test            ->  {Original, Western, Indian}
    English test            ->  {Indian, Chinese, Western}
```

The same image-only backbone is trained four times, once per cultural perspective using the corresponding annotation column from the CC-MMD dataset. At test time, each meme is routed to the three perspective models prescribed for its source culture.

---

## Repository layout

```
.
|-- src/                         Python source (training, inference, analysis)
|   |-- train_multimodal.py        End-to-end CLIP / CLIP+MuRIL / image-only training
|   |-- train_vlm.py               PaliGemma 3B fine-tuning (generative VLM baseline)
|   |-- inference.py               Single-model inference for Task A
|   |-- inference_taskb.py         Multi-perspective inference + Task B prediction assembly
|   |-- batch_inference.py         Multi-run averaging across configs
|   |-- evaluate_with_claude.py    Zero-shot LLM baseline (frontier model evaluation)
|   |-- analyze.py                 Per-class metrics, confusion matrices, plots
|   |-- data_utils.py              Multi-culture CSV loaders and label mapping
|   |-- models.py                  Custom CLIP / fusion / image-only architectures
|
|-- configs/                     One JSON per experiment (15 total)
|   |-- clip_base.json             CLIP ViT-B/32 baseline
|   |-- clip_large.json            CLIP ViT-L/14 multimodal
|   |-- image_only_clip.json       Image-only CLIP (the headline architecture)
|   |-- separate_muril.json        CLIP + MuRIL fusion
|   |-- text_only_muril.json       Text-only MuRIL ablation
|   |-- paligemma_3b.json          Generative VLM baseline
|   |-- crosscult_*.json           Perspective-specific Task B configs
|   |-- ...                        (see configs/ for the full list)
|
|-- run.sh                       Convenience wrapper: train / predict / analyze
|-- requirements.txt             Python dependencies
|-- .gitignore
```

---

## Quick start

### 1. Install

```bash
git clone <this-repo>
cd <this-repo>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data

Download the CC-MMD 2026 dataset from the official competition portal:
**https://www.codabench.org/competitions/14187/**

Place the downloaded archives under `data/`:

```
data/
|-- indian/        Tamil + Malayalam memes (MDMD)
|-- chinese/       Chinese memes (CMMD)
|-- western/       English memes (SemEval-2022 MAMI)
```

> The dataset is gated under CC BY-NC-SA 4.0 and may **not** be redistributed.
> See the competition Terms tab for full license terms.

### 3. Train

The image-only CLIP ViT-L/14 model is the headline configuration:

```bash
./run.sh train-multimodal --config configs/image_only_clip.json
```

Other useful starting points:

```bash
# CLIP + MuRIL fusion (best on Malayalam)
./run.sh train-multimodal --config configs/separate_muril.json

# Cross-cultural perspective models (Task B)
for c in original western chinese indian; do
  ./run.sh train-multimodal --config configs/crosscult_${c}.json
done
```

### 4. Predict

```bash
# Task A: single-perspective predictions
./run.sh predict --model outputs/models/<run-id> --task A

# Task B: multi-perspective prediction assembly
python src/inference_taskb.py \
    --original_model outputs/models/<original-run-id> \
    --western_model  outputs/models/<western-run-id> \
    --chinese_model  outputs/models/<chinese-run-id> \
    --indian_model   outputs/models/<indian-run-id>
```

### 5. Analyze

```bash
./run.sh analyze-model --model outputs/models/<run-id>
```

This produces per-class metrics, confusion matrices, and per-culture breakdowns alongside the trained model directory.

---

## Key design decisions

### Modality ablation
Three architectures were compared head-to-head on identical splits:

| Architecture | Aggregate dev F1 |
|---|---|
| Image-only CLIP ViT-L/14 | **0.8797** |
| CLIP + MuRIL fusion (multimodal) | 0.8767 |
| Text-only MuRIL | 0.7888 |
| PaliGemma 3B (generative VLM, zero-shot) | 0.3752 |

Image-only is competitive with the strongest multimodal configuration on the aggregate development set, motivating its use as the shared backbone for Task B.

### Perspective-specific training (Task B)
Each cultural perspective in the CC-MMD dataset is treated as a separate supervision signal. Four image-only classifiers are trained on the four annotation columns (`original_labels`, `western_labels`, `chinese_labels`, `indian_labels`). At test time, the three perspective predictions for each test culture are assembled column-wise per the official Task B protocol.

> **Naming note:** the public-facing perspective label is *Western* (matching the SemEval-2022 MAMI English partition). The dataset's CSV column header is literally `irish_labels` because the Western perspective annotators were based in Ireland; the code preserves that column name to remain compatible with the official CSVs, while all paper-facing terminology uses *Western*.

### Why cross-cultural label augmentation hurts
A naive 3x augmentation that treats each annotator's label as an independent training example degrades aggregate F1 from 0.8797 to 0.8556. Disagreeing annotators introduce contradictory supervision that the classifier cannot reconcile, indicating that perspective-aware modeling is preferable to label-stacking.

### Per-partition encoder routing
The Chinese partition's weak original-perspective F1 of 0.685 reflects a clear pipeline mismatch: the original-perspective model uses MuRIL (an Indian-language encoder with no Chinese pre-training) on Chinese OCR text. Image-only CLIP alone reaches 0.893 on the Chinese development set, indicating substantial headroom from partition-aware encoder selection.

---

## Reproducibility

Random seeds are fixed per config (default `seed: 42`). All hyperparameters are recorded in the JSON config files under `configs/`. Per-run output directories under `outputs/models/<run-id>/` are produced at training time and contain checkpoints, training curves, and the resolved config snapshot.

---

## License

Code: released under the MIT License.
Dataset: governed by the CC-MMD 2026 Terms (CC BY-NC-SA 4.0); not redistributed in this repository.

---

## Citation

If this work is useful, please cite the CC-MMD shared task overview paper (forthcoming, ICMI 2026 Grand Challenge proceedings).
