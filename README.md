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
