"""Run a frozen primary classifier. Evaluation joins labels by sample_id later."""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from building_code.config import Config
from data_io import OUT, DATASETS, labels, queries, write_json


def predict(model, tokenizer, dataset, directory, batch_size, instructor=False):
    import torch
    names = labels(dataset)
    texts = list(queries(dataset).items())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    predictions = {}
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer([text for _, text in batch], padding="max_length",
                               max_length=Config.max_len, truncation=True, return_tensors="pt")
            outputs = model(input_ids=inputs["input_ids"].to(device),
                            attention_mask=inputs["attention_mask"].to(device))
            logits = outputs if instructor else outputs.logits
            for (sample, _), scores in zip(batch, logits.softmax(-1).cpu().tolist()):
                prob = dict(zip(names, scores))
                predictions[sample] = dict(prediction=max(prob, key=prob.get), scores=prob)
    write_json(directory / "predictions.json", predictions)


def main(dataset="building_codes"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=dataset)
    parser.add_argument("--model", choices=["bert", "roberta"], default="roberta")
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--runs", type=int, default=Config.num_runs)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for seed in range(args.seed, args.seed + args.runs):
        path = OUT / args.dataset / args.model / str(seed)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        if list(map(model.config.id2label.get, range(model.config.num_labels))) != labels(args.dataset):
            raise ValueError(f"Checkpoint labels disagree with {args.dataset}")
        predict(model, AutoTokenizer.from_pretrained(path), args.dataset, path, Config.batch_size)
        del model


if __name__ == "__main__":
    main()
