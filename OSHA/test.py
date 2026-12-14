"""Predict once with the validation-selected INSTRUCTOR model."""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_io import OUT, read_json
from building_code.test import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import torch
    from OSHA.train import Config
    from OSHA.model import ClassificationModel
    directory = OUT / "osha" / "instructor" / str(args.seed)
    cfg = Config()
    info = read_json(directory / "training.json")
    if info["label2id"] != cfg.label2id:
        raise ValueError("Check OSHA label mapping")
    model = ClassificationModel(cfg)
    model.load_state_dict(torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True))
    predict(model, model.instructor.tokenizer, "osha", directory, cfg.batch_size, instructor=True)


if __name__ == "__main__":
    main()
