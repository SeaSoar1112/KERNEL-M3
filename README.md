# KERNEL-M3

KERNEL-M3 trains separate English and Chinese models on [MET-Meme](https://github.com/liaolianfoka/MET-Meme-A-Multi-modal-Meme-Dataset-Rich-in-Metaphors). Each model predicts metaphor occurrence, intent, offensiveness and sentiment from precomputed CLIP image vectors and multilingual BERT (mBERT) features.

## Quick start

Use Python 3.10 and run the commands from the repository root. A CPU works for a short check. CUDA is selected automatically when available.

```bash
python -m pip install -r requirements.txt
python main.py --help
```

Training and evaluation use the prepared PKL shards under `data/en/` and `data/ch/`. The files under `data/gemini_pkl/` are cached Gemini 2.0 Flash outputs and are not needed for training or evaluation. A source-only copy needs the training shards for the selected languages. Only load data and checkpoints from a trusted source. The training program runs offline and needs no API key, raw images or encoder downloads.

To check the full pipeline with a small model, run one epoch and load its checkpoint again.

```bash
python main.py --languages en --device cpu --hidden_dim 32 --batch_size 64 --epochs 1 --checkpoint_dir checkpoints/smoke --no_matrix_output
python main.py --mode test --languages en --device cpu --batch_size 64 --checkpoint_path checkpoints/smoke/1124 --no_matrix_output
```

## Main experiment

```bash
python main.py --mode train --languages en ch --seed 1124
python main.py --mode eval --languages en ch --checkpoint_path checkpoints/1124
```

Use `--languages ch` or `--languages en` for one language. The two models use the same hyperparameters and independent weights. The defaults are 100 epochs, batch size 8, hidden dimension 1024, 15 memory slots, AdamW with weight decay 0.01 and a cosine OneCycleLR schedule with peak learning rate 4e-5 and warmup fraction 0.25.

For the 200-epoch configuration, run the following command once for each seed of interest (42, 1110, 1334, 3407 or 114514).

```bash
python main.py --languages en ch --epochs 200 --learning_rate 5e-5 --seed 42
```

The trainer selects the checkpoint with the highest mean validation accuracy across the four tasks. It validates every five epochs and at the final epoch. Early stopping uses a patience of three validation checks and a minimum improvement of 0.0001. The trainer evaluates the selected checkpoint on the test set.

- Training writes `config.json`, `best_model.pth`, `val_results.json` and `test_results.json` under `checkpoints/<seed>/<language>/`. Use another `--checkpoint_dir` to keep multiple runs with the same seed.
- `--mode eval` evaluates validation and test splits. `--mode test` evaluates only the test split. Both use checkpoints produced by this code and write metrics to `results/<language>/` by default. Use `--results_dir` to separate evaluations.
- Metrics include accuracy, support-weighted precision and support-weighted recall. For these single-label tasks, weighted recall equals accuracy. Confusion matrices use true classes as rows and predictions as columns. `--no_matrix_output` hides the matrices in the terminal and preserves them in JSON.

## Training shards

| Language | Train | Validation | Test | PKL files |
| --- | ---: | ---: | ---: | ---: |
| English (`en`) | 2,396 | 798 | 800 | 9 |
| Chinese (`ch`) | 3,627 | 1,209 | 1,209 | 14 |

The original splits use distinct sample IDs. Some IDs refer to duplicate content. In the Chinese test split, 21 of 1,209 examples match a training example in both decoded image pixels and the mBERT embedding of the meme text. The splits are preserved for reproducibility.

The loader reads `data/<language>/<split>_mbert_clip_NNN.pkl`. The split is `train`, `val` or `test`. Each sequence starts at `000` and each file holds up to 512 examples. Keep the original split membership and order. Pass `--data_dir` to point to a different directory containing `en/` and `ch/`.

Each file is a dictionary with numeric arrays and a small index containing `language`, `split`, `start`, `total` and `image_names`.

| Key | Contents |
| --- | --- |
| `img_features` | 512-dimensional CLIP ViT-B/16 image embeddings |
| `text_features` | 768-dimensional mBERT embeddings of meme text, with zeros for missing text |
| `gemini_image_features`, `gemini_text_features`, `gemini_mix_features` | 768-dimensional mBERT embeddings of the three Gemini descriptions |
| `memory_features`, `memory_offsets`, `memory_confidence` | Packed mBERT memory vectors, per-sample slice boundaries and stored confidence values. The network computes its own attention confidence. |
| `task_cot_conclusions` | One array per task. Each row concatenates a pseudo-label vector with a 768-dimensional mBERT rationale embedding. |
| `human_hard_labels` | Four zero-based class indices in the order metaphor (2 classes), intention (5), offensive (4), sentiment (7) |

The 23 training shards contain numeric inputs, labels and sample identifiers. They exclude raw images, meme text, generated text and memory triples. The original MET-Meme download alone does not include these model-specific features.

## Cached Gemini 2.0 Flash outputs

The original knowledge-generation model, Gemini 2.0 Flash, is no longer available. This repository includes its cached Global-CoT descriptions (with their mBERT vectors) and the four Task-CoT responses so that the knowledge-generation stage can be inspected without calling the model. Task-CoT pseudo-labels and mBERT rationale embeddings used by the model are included in the training shards.

### Global-CoT descriptions and mBERT vectors

`data/gemini_pkl/` contains six pickled lists with the Global-CoT descriptions. Each file covers one language and one Gemini input type.

| Gemini input | Chinese file | Records | English file | Records |
| --- | --- | ---: | --- | ---: |
| Image | `gemini_ch_image.pkl` | 6,045 | `gemini_en_image.pkl` | 3,994 |
| Text | `gemini_ch_text.pkl` | 5,817 | `gemini_en_text.pkl` | 3,937 |
| Image and text | `gemini_ch_mix.pkl` | 6,045 | `gemini_en_mix.pkl` | 3,994 |

Each record has `images_name`, `language`, `text_field`, `original_text` (the Gemini description) and `text_features` (its 768-dimensional mBERT vector). Match `images_name` to `image_names` in the training shards. The text-only files omit 228 Chinese and 57 English samples with no text. The loader uses the vectors already included in the training shards, with zeros in those missing positions.

### Task-CoT responses

`gemini_ch_task_cot_text.pkl` and `gemini_en_task_cot_text.pkl` contain the raw Task-CoT response text as pickled lists, one record per meme.

| File | Records |
| --- | ---: |
| `gemini_ch_task_cot_text.pkl` | 6,045 |
| `gemini_en_task_cot_text.pkl` | 3,994 |

Each record has `images_name`, `language`, `task_metaphor`, `task_intention`, `task_offensive` and `task_sentiment`. `images_name` matches `image_names` in the training shards. The meme text and raw images are not included; obtain the original dataset from MET-Meme.


## Implementation

- [main.py](main.py) handles training and evaluation options.
- [data_loader.py](data_loader.py) loads each split, pads memory vectors and extracts the Task-CoT pseudo-labels.
- [model.py](model.py) implements multimodal fusion, confidence-aware memory attention, expert routing and the four task heads.
- [train.py](train.py) handles optimization, validation, checkpoint selection and evaluation.

The model retains the original training behavior of the memory alignment projection. It is initialized on the first loss computation and kept fixed. Evaluation reports the metrics directly from the predictions.

Tested on CPU with Python 3.10.20, PyTorch 2.5.1, NumPy 2.2.6, scikit-learn 1.7.2 and tqdm 4.67.3.

## Scope

This repository trains and evaluates KERNEL-M3 from precomputed features. The prompt templates used to obtain the cached responses are given in the appendix of the associated manuscript. Raw MET-Meme images and meme text are not redistributed; they remain available from the original dataset. Baseline reimplementations and the MultiOFF transfer experiment are not included.

## License

The code is released under the [MIT License](LICENSE). The cached Gemini outputs are provided for research reproducibility. MET-Meme and its annotations remain subject to the terms of the original dataset; this repository does not redistribute the original images or meme text. Check the dataset's terms before using or redistributing derived features.

## Dataset credit

Bo Xu et al., [*MET-Meme: A Multimodal Meme Dataset Rich in Metaphors*](https://sigir.org/sigir2022/program/proceedings/), SIGIR 2022. See the [authors' repository](https://github.com/liaolianfoka/MET-Meme-A-Multi-modal-Meme-Dataset-Rich-in-Metaphors) and [dataset page](https://www.kaggle.com/datasets/liaolianfoka/met-meme). Check the applicable permissions before redistributing annotations, generated descriptions or derived features.
