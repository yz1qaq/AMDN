# AMDN

An initial release of the AMDN model definition and image classification dataset.
This repository does not yet provide a complete training or reproduction pipeline.

## Contents

```text
model.py
requirements.txt
DATA/
  train.csv
  test.csv
  images/
model/                         # create locally; weights are not distributed
  chinese-clip-vit-base-patch16/
```

The dataset combines Chinese and English samples, with **2,880 training images**
and **720 test images**. The existing split is preserved. Images are stored once
under `DATA/images/`; paths in both CSV files are relative to `DATA/`.

## Environment

Use Python 3.10 or newer. Install a PyTorch build appropriate for your operating
system and GPU from [PyTorch](https://pytorch.org/get-started/locally/), then install
the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The public definition has been smoke-tested with PyTorch 2.8.0 and Transformers
4.57.6 using a small synthetic backbone. This is not a claim that released training
results can be reproduced with these dependencies alone.

## Pretrained Backbone

Download [Chinese-CLIP ViT-Base-Patch16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)
separately and place the complete Hugging Face model directory at:

```text
model/chinese-clip-vit-base-patch16/
```

Keep its original configuration, weight, tokenizer, and image processor files.
The default loader uses local files only. Another local directory can be supplied
through `clip_model_name_or_path`. No pretrained or task-specific weights are
included in this repository.

## Model Interface

The entry point is `AMDN` in `model.py`. Instantiate separate models with
`task_type="task1"` and `task_type="task2"`. Architecture and objective options
without defaults must be supplied explicitly; experiment configurations are not
part of this release.

Inputs:

| Tensor | Shape |
| --- | --- |
| `pixel_values` | `[batch, channels, height, width]` |
| `input_ids` | `[batch, 3, sequence_length]` |
| `attention_mask` | `[batch, 3, sequence_length]` |

Text inputs follow this fixed order: `literal_visual_evidence`,
`social_topic_context`, `symbolic_relation_clues`. The extraction procedure,
prompts, and extracted text are **not distributed**. The model therefore cannot
be run end to end from the released images alone.

Task 1 returns two-class metaphor logits. Task 2 returns separate three-class
polarity and intensity logits. The optional label arguments use zero-based class
indices; subtract one from the CSV polarity and intensity labels before passing
them to the model. Metaphor labels are unchanged.

## Training objective

Use `gap_mode="absolute"` for the anchor-relative discrepancies in the paper.
Inference needs no labels or loss configuration. Before passing batch labels,
call `configure_loss` once with **all training labels**, not a minibatch or the
evaluation split. Repeat this when resuming training: class weights are not
stored in checkpoints. For example, with zero-based 1-D integer tensors:

```python
task1_model.configure_loss(
    metaphor_labels=train_metaphor, class_weight_power=0.3898648271045586,
    label_smoothing=0.060147885733407826, focal_gamma=1.5815707429576231,
)
task2_model.configure_loss(
    sentiment_labels=train_sentiment, intensity_labels=train_intensity,
    class_weight_power=0.3909125462401204, label_smoothing=0.1418588404325908,
    focal_gamma=0.48744227790345185, task2_joint_loss_weight=0.6099571917412488,
)
```

The returned `loss` uses class-weighted focal cross-entropy with label smoothing
and the interval penalty. Task 2 adds a joint loss over the nine sums of polarity
and intensity logits. Its class weights come from observed training pairs, not
from multiplying marginal weights. The constructor controls `boundary_loss_weight`
and `intensity_loss_weight` separately.

## Dataset Labels

The manifests contain `language`, `picture`, `image_path`, `是否有隐喻`,
`情感倾向`, and `情感强度`.

| CSV field | Values |
| --- | --- |
| `是否有隐喻` | 0: non-metaphor; 1: metaphor |
| `情感倾向` | 1: negative; 2: neutral; 3: positive |
| `情感强度` | 1: high; 2: medium; 3: low |

Images retain their original bytes. A small number of files have a `.jpg`
extension but contain PNG, WebP, or AVIF data. Use a decoder that identifies the
format from the file contents; Pillow 12.3.0 successfully decoded every image
during the release checks.

The data originate from the CCAC 2026 visual metaphor and affective analysis
benchmark. Original images and annotations remain subject to their respective
owners' rights and the original dataset terms. This release does not grant
additional rights to third-party content.

## Release Scope

Training scripts, training configurations, tuning histories, extraction scripts,
extracted text, model checkpoints, experimental outputs, and manuscript material
are intentionally excluded. No API credentials are required by the released code.
