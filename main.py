"""Command-line entry point for the KERNEL-M3 main experiment."""

import argparse
from pathlib import Path

import torch

from data_loader import MemeDataLoader
from train import LanguageTrainer, evaluate, load_model, report, save_json


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train or evaluate KERNEL-M3 on MET-Meme.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["train", "eval", "test"],
        default="train",
        help="eval scores validation and test, test scores only the test split",
    )
    parser.add_argument("--languages", nargs="+", choices=["en", "ch"], default=["en", "ch"])
    parser.add_argument("--data_dir", default=str(Path(__file__).resolve().parent / "data"))
    parser.add_argument("--checkpoint_dir", default="./checkpoints", help="training output root")
    parser.add_argument(
        "--checkpoint_path", help="seed directory or a single best_model.pth for evaluation"
    )
    parser.add_argument("--results_dir", default="./results", help="evaluation output root")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1124)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=4e-5)
    parser.add_argument("--min_lr", type=float, default=5e-7, help="scale used to compute final_div_factor")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.25)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--max_memory_tokens", type=int, default=15)
    parser.add_argument("--validation_interval", type=int, default=5)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--verbose", action="store_true", help="print split sizes")
    parser.add_argument(
        "--no_matrix_output", action="store_true", help="hide confusion matrices in the terminal"
    )
    args = parser.parse_args()
    if args.mode != "train":
        if not args.checkpoint_path:
            parser.error("--mode eval and --mode test require --checkpoint_path")
        path = Path(args.checkpoint_path)
        if not path.exists():
            parser.error(f"Checkpoint path does not exist: {path}")
        if path.is_file() and len(args.languages) != 1:
            parser.error("Specify one language with --languages when using a checkpoint file")
    if len(set(args.languages)) != len(args.languages):
        parser.error("Each language can only be specified once")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count")
    if args.hidden_dim < 8 or args.hidden_dim % 8:
        parser.error("--hidden_dim must be a positive multiple of 8")
    if min(args.epochs, args.validation_interval, args.early_stopping_patience, args.max_memory_tokens) < 1:
        parser.error("Epochs, validation interval, patience and memory size must be positive")
    if not 0 < args.warmup_ratio < 1 or args.learning_rate <= 0 or args.min_lr < 0:
        parser.error("Check the learning rates and use a warmup ratio strictly between 0 and 1")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    return args


def evaluate_language(args, language):
    path = Path(args.checkpoint_path)
    if path.is_dir():
        path = path / language / "best_model.pth"
    model, memory_tokens = load_model(path, language, args.device)
    data = MemeDataLoader(args.data_dir)
    splits = ("val", "test") if args.mode == "eval" else ("test",)
    for split in splits:
        loader = data.get_dataloader(
            language,
            split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_memory_tokens=memory_tokens,
            verbose=args.verbose,
        )
        results = evaluate(model, loader, language, args.device)
        print(f"{language} {split}")
        report(results, show_matrix=not args.no_matrix_output)
        save_json(Path(args.results_dir) / language / f"{split}_results.json", results)


def main():
    args = parse_args()
    print(f"KERNEL-M3  {args.mode}  {args.device}")
    for language in args.languages:
        if args.mode == "train":
            LanguageTrainer(args, language).train()
        else:
            evaluate_language(args, language)


if __name__ == "__main__":
    main()
