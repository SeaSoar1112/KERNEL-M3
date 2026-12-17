# KERNEL-M³ 🚀

This is the official PyTorch implementation of **"Reliable Multimodal Meme Reasoning via Dual-Track Chain-of-Thought and Confidence-Aware Knowledge Integration"**.

KERNEL-M³ is a knowledge-enhanced reasoning network for multimodal meme understanding. It combines Dual-Track Chain-of-Thought (DT-CoT) analyses, explicit structured knowledge, confidence-aware knowledge fusion, and task-ordered multi-task learning for English and Chinese memes.

## 📜 Abstract

Understanding multimodal memes requires linking literal image and text content to intended meaning, often through contextual knowledge. Existing approaches commonly rely on implicit multimodal fusion or address tasks separately, and typically treat auxiliary knowledge as uniformly relevant, even though its usefulness varies across memes. We propose the Knowledge-Enhanced Reasoning Network with Explicit Logic for Multimodal Meme Meaning (KERNEL-M³). Dual-Track Chain-of-Thought (DT-CoT) prompting generates complementary analyses for each meme. Global-CoT examines image and text separately before combining their interpretations, while Task-CoT supplies rationales and pseudo-labels for soft supervision and routing. A parser converts these narratives into structured knowledge. The Context-Aware Confidence Network (CAC-Net) then weights its contribution through prior-aware attention and posterior gating. A conditionally cascaded Mixture-of-Experts (MoE) implements the task order Metaphor → Intention → Offensiveness, with sentiment modeled in parallel. On MET-Meme, KERNEL-M³ achieves the highest accuracy among the evaluated methods across all eight language–task settings. Additional ablation studies and same-source controls support the contributions of the proposed components and downstream learning, while runtime measurements and a cross-dataset transfer experiment assess inference cost and performance beyond MET-Meme.

## ✨ Highlights

- Dual-Track Chain-of-Thought prompting separates global image–text analysis from task-specific reasoning.
- A parser converts the generated analyses into explicit structured knowledge for inspection and reuse.
- CAC-Net weights knowledge entries through prior-aware attention and posterior gating.
- A conditionally cascaded MoE shares information in the order metaphor → intention → offensiveness, while modeling sentiment in parallel.
- Separate English and Chinese models cover four meme-understanding tasks.
- The repository releases the training and evaluation code, preprocessed features, and cached Gemini 2.0 Flash outputs.

## 🌻 Network Architecture

<img src="Figures/architecture.png" alt="KERNEL-M³ architecture">

The architecture of KERNEL-M³. The MLLM generates both DT-CoT tracks. The four expert groups address metaphor recognition (MR), intention detection (ID), offensiveness detection (OD), and sentiment analysis (SA).

## 🪄 Code Usage

### Requirements

Use Python 3.10 and run the commands from the repository root. A CPU works for a short check; CUDA is selected automatically when available.

```bash
python -m pip install -r requirements.txt
python main.py --help
```

### To Train

```bash
python main.py --mode train --languages en ch --seed 1124
```

Use `--languages en` or `--languages ch` to train one language. The two models use the same hyperparameters and independent weights. Training uses the prepared PKL shards under `data/en/` and `data/ch/`; no raw images, encoder downloads, or API key are needed. Checkpoints, configuration files, and validation/test results are written under `checkpoints/<seed>/<language>/`.

For the 200-epoch configuration used for the five-seed runs, run the following command once for each seed of interest (42, 1110, 1334, 3407 or 114514):

```bash
python main.py --mode train --languages en ch --epochs 200 --learning_rate 5e-5 --seed 42
```

### To Evaluate

```bash
python main.py --mode eval --languages en ch --checkpoint_path checkpoints/1124
```

`--mode eval` evaluates the validation and test splits; `--mode test` evaluates only the test split. Metrics are written to `results/<language>/` by default.

### Quick CPU Check

```bash
python main.py --languages en --device cpu --hidden_dim 32 --batch_size 64 --epochs 1 --checkpoint_dir checkpoints/smoke --no_matrix_output
python main.py --mode test --languages en --device cpu --batch_size 64 --checkpoint_path checkpoints/smoke/1124 --no_matrix_output
```

## 📦 Data and Cached Outputs

This repository includes the 23 preprocessed feature shards and the cached Gemini 2.0 Flash outputs, so the main training and evaluation pipeline runs offline.

### Feature Shards

| Language | Train | Validation | Test | PKL files |
| --- | ---: | ---: | ---: | ---: |
| English (`en`) | 2,396 | 798 | 800 | 9 |
| Chinese (`ch`) | 3,627 | 1,209 | 1,209 | 14 |

The loader reads `data/<language>/<split>_mbert_clip_NNN.pkl`, with splits `train`, `val`, and `test`. Each sequence starts at `000`, and each file holds up to 512 examples. Pass `--data_dir` to point to a different directory containing `en/` and `ch/`.

<details>
<summary><b>Feature shard keys</b></summary>

| Key | Contents |
| --- | --- |
| `img_features` | 512-dimensional CLIP ViT-B/16 image embeddings |
| `text_features` | 768-dimensional mBERT embeddings of meme text, with zeros for missing text |
| `gemini_image_features`, `gemini_text_features`, `gemini_mix_features` | 768-dimensional mBERT embeddings of the three Gemini descriptions |
| `memory_features`, `memory_offsets`, `memory_confidence` | Packed mBERT memory vectors, per-sample slice boundaries, and stored confidence values |
| `task_cot_conclusions` | One array per task; each row concatenates a pseudo-label vector with a 768-dimensional mBERT rationale embedding |
| `human_hard_labels` | Four zero-based class indices in the order metaphor (2 classes), intention (5), offensive (4), sentiment (7) |

The 23 shards contain numeric inputs, labels, and sample identifiers. They exclude raw images, meme text, generated text, and memory triples.

</details>

### Cached Gemini 2.0 Flash Outputs

The original knowledge-generation model, Gemini 2.0 Flash, is no longer available. Its cached Global-CoT descriptions (with mBERT vectors) and the four Task-CoT responses are included under `data/gemini_pkl/`.

| Files | Contents |
| --- | --- |
| `gemini_{ch,en}_{image,text,mix}.pkl` | Global-CoT image, text, and joint descriptions with their 768-dimensional mBERT vectors |
| `gemini_{ch,en}_task_cot_text.pkl` | Raw Task-CoT responses for metaphor, intention, offensiveness, and sentiment |

<details>
<summary><b>Record formats</b></summary>

Each description record contains `images_name`, `language`, `text_field`, `original_text` (the Gemini description), and `text_features` (its mBERT vector). The text-only files omit 228 Chinese and 57 English samples with no text; the loader uses zeros for those positions.

Each Task-CoT record contains `images_name`, `language`, `task_metaphor`, `task_intention`, `task_offensive`, and `task_sentiment`. The `images_name` field matches `image_names` in the training shards.

Task-CoT pseudo-labels and mBERT rationale embeddings are also stored in the training shards as `task_cot_conclusions`.

</details>

## 📚 Dataset

We use [MET-Meme](https://github.com/liaolianfoka/MET-Meme-A-Multi-modal-Meme-Dataset-Rich-in-Metaphors):

> Bo Xu et al., *MET-Meme: A Multimodal Meme Dataset Rich in Metaphors*, SIGIR 2022.

The raw MET-Meme dataset is not redistributed in this repository. Please obtain the images and meme text from the [authors' repository](https://github.com/liaolianfoka/MET-Meme-A-Multi-modal-Meme-Dataset-Rich-in-Metaphors) or the [dataset page](https://www.kaggle.com/datasets/liaolianfoka/met-meme), and check the applicable permissions before using or redistributing annotations, generated descriptions, or derived features. The architecture figure reproduces one illustrative example from the manuscript.

The prompt templates used to obtain the cached responses are provided in the appendix of the manuscript. Baseline reimplementations and the MultiOFF transfer experiment are not included.

## 🧷 Citation

If this work is helpful to you, please cite the associated manuscript:

```bibtex
@article{kernelm3,
  title   = {Reliable Multimodal Meme Reasoning via Dual-Track Chain-of-Thought and Confidence-Aware Knowledge Integration},
  author  = {Han, Hu and Yuan, Haixiang and Xu, Xuefeng and Li, Dong and Zheng, Yunqi},
  journal = {Neurocomputing},
  note    = {Under review},
  url     = {https://github.com/SeaSoar1112/KERNEL-M3}
}
```

## 😊 Contact

If you have any questions, please contact Haixiang Yuan at zhangtai_1112@126.com.

## 📄 License

The code is released under the [MIT License](LICENSE). MET-Meme and its annotations remain subject to the terms of the original dataset.
