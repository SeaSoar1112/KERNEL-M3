"""Load the fixed MET-Meme splits from trusted mBERT and CLIP feature files."""

import pickle
from bisect import bisect_right
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, default_collate


# Column order of human_hard_labels and prefix widths of the Task-CoT vectors.
TASKS = {"metaphor": 2, "intention": 5, "offensive": 4, "sentiment": 7}
SPLITS = ("train", "val", "test")
FEATURE_DIMS = {
    "img_features": 512,
    "text_features": 768,
    "gemini_image_features": 768,
    "gemini_text_features": 768,
    "gemini_mix_features": 768,
}


class _FeatureUnpickler(pickle.Unpickler):
    """Allow only the NumPy constructors used by the numeric feature files."""

    def find_class(self, module, name):
        if (module, name) not in {
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
        }:
            raise pickle.UnpicklingError(f"Unexpected reference {module}.{name}")
        return super().find_class(module, name)


class MemeDataset(Dataset):
    """Keep each shard in memory once. Pad the variable-length memory on access."""

    def __init__(self, data_dir, language, split, max_memory_tokens=15):
        if language not in ("en", "ch") or split not in SPLITS:
            raise ValueError(f"Unknown split {language}/{split}")
        if max_memory_tokens < 1:
            raise ValueError("max_memory_tokens must be positive")
        self.language = language
        self.max_memory_tokens = max_memory_tokens
        self.shards = []
        self.starts = []
        directory = Path(data_dir) / language
        pattern = f"{split}_mbert_clip_*.pkl"
        paths = sorted(directory.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No feature files matching {directory / pattern}")

        count = 0
        for path in paths:
            with path.open("rb") as stream:
                part = _FeatureUnpickler(stream).load()
            if part["language"] != language or part["split"] != split or part["start"] != count:
                raise ValueError(f"Missing, out-of-order or mismatched shard at {path}")
            if count == 0:
                self.total = part["total"]
            n = len(part["image_names"])
            offsets = part["memory_offsets"]
            if (
                part["total"] != self.total
                or len(offsets) != n + 1
                or offsets[0] != 0
                or (offsets[1:] < offsets[:-1]).any()
            ):
                raise ValueError(f"Inconsistent sample or memory counts in {path}")

            shapes = {k: (n, dim) for k, dim in FEATURE_DIMS.items()}
            shapes["human_hard_labels"] = (n, len(TASKS))
            shapes["memory_features"] = (offsets[-1], 768)
            shapes["memory_confidence"] = (offsets[-1],)
            for key, shape in shapes.items():
                if part[key].shape != shape:
                    raise ValueError(f"Expected shape {shape} for {key} in {path}")
                part[key] = torch.from_numpy(part[key])
            for task, classes in TASKS.items():
                features = part["task_cot_conclusions"][task]
                if features.shape != (n, 768 + classes):
                    raise ValueError(f"Invalid Task-CoT features for {task} in {path}")
                part["task_cot_conclusions"][task] = torch.from_numpy(features)
            self.starts.append(count)
            self.shards.append(part)
            count += n

        if count != self.total:
            raise ValueError(f"Incomplete {language}/{split} split, found {count} of {self.total} samples")

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        if not 0 <= idx < self.total:
            raise IndexError(idx)
        part = self.shards[bisect_right(self.starts, idx) - 1]
        i = idx - part["start"]
        # The original memory order is multimodal, image, then text.
        start, end = part["memory_offsets"][i : i + 2]
        size = min(self.max_memory_tokens, end - start)
        memory = torch.zeros(self.max_memory_tokens, 768)
        confidence = torch.zeros(self.max_memory_tokens)
        memory[:size] = part["memory_features"][start : start + size]
        confidence[:size] = part["memory_confidence"][start : start + size]
        return {
            **{key: part[key][i] for key in FEATURE_DIMS},
            "image_names": part["image_names"][i],
            "indices": idx,
            "language": self.language,
            "memory_features": memory,
            "memory_confidence": confidence,
            "human_hard_labels": part["human_hard_labels"][i],
            "task_cot_conclusions": {t: part["task_cot_conclusions"][t][i] for t in TASKS},
        }


def _collate_fn(samples):
    batch = default_collate(samples)
    batch["language"] = samples[0]["language"]
    batch["task_cot_onehot_labels"] = {
        task: batch["task_cot_conclusions"][task][:, :classes].contiguous()
        for task, classes in TASKS.items()
    }
    return batch


class MemeDataLoader:
    def __init__(self, data_dir="./data"):
        self.data_dir = Path(data_dir)

    def get_dataloader(
        self,
        language,
        split="train",
        batch_size=32,
        shuffle=None,
        num_workers=0,
        max_memory_tokens=15,
        verbose=False,
    ):
        dataset = MemeDataset(self.data_dir, language, split, max_memory_tokens)
        if verbose:
            print(f"{language}/{split}  {len(dataset)} samples")
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=(split == "train") if shuffle is None else shuffle,
            collate_fn=_collate_fn,
        )

    def get_all_dataloaders(
        self, language, batch_size=32, num_workers=0, max_memory_tokens=15, verbose=False
    ):
        return {
            split: self.get_dataloader(
                language,
                split,
                batch_size=batch_size,
                num_workers=num_workers,
                max_memory_tokens=max_memory_tokens,
                verbose=verbose,
            )
            for split in SPLITS
        }
