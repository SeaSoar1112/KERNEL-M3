"""Train one KERNEL-M3 model per language and evaluate held-out splits."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from data_loader import MemeDataLoader, TASKS
from model import create_model


CLASS_LABELS = {
    "metaphor": ["No Metaphor", "Metaphor"],
    "intention": ["interactive", "expressive", "purely entertaining", "offensive", "other"],
    "offensive": ["non-Offensive", "slightly offensive", "moderately offensive", "very offensive"],
    "sentiment": ["happiness", "love", "anger", "sorrow", "fear", "hate", "surprise"],
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {key: to_device(value, device) for key, value in obj.items()}
    return obj


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


@torch.no_grad()
def evaluate(model, dataloader, language, device):
    model.eval()
    labels, predictions = [], []
    for batch in dataloader:
        # Keep the human annotation out of the forward pass during evaluation.
        labels.append(batch.pop("human_hard_labels"))
        logits = model(to_device(batch, device))["logits"]
        predictions.append(torch.stack([logits[t].argmax(dim=-1) for t in TASKS], dim=1).cpu())

    labels = torch.cat(labels).numpy()
    predictions = torch.cat(predictions).numpy()
    results = {}
    for column, (task, classes) in enumerate(TASKS.items()):
        y_true, y_pred = labels[:, column], predictions[:, column]
        precision, recall, _, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        results[f"{language}_{task}"] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision),
            "recall": float(recall),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(classes)).tolist(),
            "class_labels": CLASS_LABELS[task],
        }
    return results


def report(results, show_matrix=False):
    print(f"{'Task':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10}")
    for task, row in results.items():
        print(f"{task:<20} {row['accuracy']:10.4f} {row['precision']:10.4f} {row['recall']:10.4f}")
        if show_matrix:
            print(np.asarray(row["confusion_matrix"]))


def load_model(path, language, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["language"] != language:
        raise ValueError(f"Expected a {language} checkpoint at {path}")
    state = checkpoint["model_state_dict"]
    hidden_dim = state["img_proj.weight"].shape[0]
    model = create_model(hidden_dim=hidden_dim, state_dict=state)
    return model.to(device), checkpoint["max_memory_tokens"]


class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None

    def __call__(self, score):
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class LanguageTrainer:
    def __init__(self, config, language):
        self.config = config
        self.language = language
        self.device = config.device
        set_seed(config.seed)

        self.checkpoint_dir = Path(config.checkpoint_dir) / str(config.seed) / language
        self.best_path = self.checkpoint_dir / "best_model.pth"
        self.dataloaders = MemeDataLoader(config.data_dir).get_all_dataloaders(
            language,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            max_memory_tokens=config.max_memory_tokens,
            verbose=config.verbose,
        )
        self.model = create_model(hidden_dim=config.hidden_dim).to(self.device)
        self.optimizer = AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        total_steps = len(self.dataloaders["train"]) * config.epochs
        # Retain the original OneCycleLR scaling, including its initial division by 25.
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            total_steps=total_steps,
            pct_start=config.warmup_ratio,
            anneal_strategy="cos",
            final_div_factor=config.learning_rate / config.min_lr if config.min_lr > 0 else 1e4,
        )
        self.early_stopping = EarlyStopping(patience=config.early_stopping_patience)
        self.best_avg_acc = -1.0

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        loader = self.dataloaders["train"]
        for batch in tqdm(loader, desc=f"{self.language} {epoch}/{self.config.epochs}", leave=False):
            batch = to_device(batch, self.device)
            self.optimizer.zero_grad()
            loss = self.model(batch)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}")
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    def validate(self, epoch):
        results = evaluate(self.model, self.dataloaders["val"], self.language, self.device)
        avg_acc = float(np.mean([row["accuracy"] for row in results.values()]))
        print(f"{self.language} epoch {epoch}  mean validation accuracy {avg_acc:.4f}")
        if avg_acc > self.best_avg_acc:
            self.best_avg_acc = avg_acc
            torch.save(
                {
                    "epoch": epoch,
                    "language": self.language,
                    "max_memory_tokens": self.config.max_memory_tokens,
                    "model_state_dict": self.model.state_dict(),
                    "best_avg_acc": avg_acc,
                },
                self.best_path,
            )
            save_json(self.checkpoint_dir / "val_results.json", results)
        return self.early_stopping(avg_acc)

    def train(self):
        save_json(self.checkpoint_dir / "config.json", vars(self.config))
        for epoch in range(1, self.config.epochs + 1):
            loss = self.train_epoch(epoch)
            print(f"{self.language} epoch {epoch}  train loss {loss:.4f}")
            if epoch % self.config.validation_interval == 0 or epoch == self.config.epochs:
                if self.validate(epoch):
                    break

        # Only the best validation checkpoint is scored on the test set.
        checkpoint = torch.load(self.best_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print(f"{self.language} test  selected epoch {checkpoint['epoch']}")
        results = evaluate(self.model, self.dataloaders["test"], self.language, self.device)
        report(results, show_matrix=not self.config.no_matrix_output)
        save_json(self.checkpoint_dir / "test_results.json", results)
