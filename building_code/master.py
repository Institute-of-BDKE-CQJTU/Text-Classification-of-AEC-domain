"""Fixed hyperparameters in Section 5.1. Select each checkpoint on validation only."""
import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from building_code.config import Config, backbone
from data_io import DATASETS, OUT, write_json


def main(dataset="building_codes"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=dataset)
    parser.add_argument("--model", choices=["bert", "roberta"], default="roberta")
    parser.add_argument("--runs", type=int, default=Config.num_runs)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--lr", type=float, default=Config.lr)
    args = parser.parse_args()
    if min(args.runs, args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("Use positive hyperparameters and run count.")
    from building_code.train import train_and_evaluate_model
    from building_code.utils import seed_everything
    for index in range(args.runs):
        seed = args.seed + index
        seed_everything(seed)
        directory = OUT / args.dataset / args.model / str(seed)
        checkpoint = backbone(args.dataset, args.model)
        start = time.monotonic()
        result = train_and_evaluate_model(args, checkpoint, directory)
        write_json(directory / "training.json", dict(vars(args), seed=seed, backbone=checkpoint,
                   seconds=time.monotonic() - start, **result))


if __name__ == "__main__":
    main()
