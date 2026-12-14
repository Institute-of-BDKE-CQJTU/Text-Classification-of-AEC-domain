"""Join test labels by ID. One file represents one complete run."""
import argparse
import glob
import json
from pathlib import Path
from statistics import mean, stdev

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_io import DATASETS, labels, read_json, records, write_json

INVALID = "<invalid>"


def evaluate(rows, truth, names):
    if rows.keys() != truth.keys():
        raise ValueError("Prediction IDs must exactly match the complete fixed test partition")
    results = {}
    if all("auxiliary" in r for r in rows.values()):
        covered = sum(r["auxiliary"] in names and r["primary"] in names
                      and r["primary"] != r["auxiliary"] and truth[i] in (r["primary"], r["auxiliary"])
                      for i, r in rows.items())
        results.update(covered=covered, coverage=covered / len(truth))
    if any("prediction" in r for r in rows.values()) or not results:
        actual = list(truth.values())
        pred = [rows[i]["prediction"] if "prediction" in rows[i] else rows[i]["primary"] for i in truth]
        pred = [c if c in names else INVALID for c in pred]
        order = names + ([INVALID] if INVALID in pred else [])
        report = classification_report(actual, pred, labels=order, output_dict=True, zero_division=0)
        weighted = report["weighted avg"]
        results.update(n=len(actual), correct=sum(x == y for x, y in zip(actual, pred)),
                       invalid=pred.count(INVALID), accuracy=accuracy_score(actual, pred),
                       precision=weighted["precision"], recall=weighted["recall"],
                       weighted_f1=weighted["f1-score"], class_metrics={c: report[c] for c in names},
                       labels=order, confusion_matrix=confusion_matrix(actual, pred, labels=order).tolist())
    return results


def summarize(runs):
    summary = {}
    for key, value in runs[0].items():
        if isinstance(value, (int, float)):
            values = [r[key] for r in runs]
            summary[key] = {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None}
    return summary


def main(dataset="building_codes"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=dataset)
    parser.add_argument("files", nargs="+", help="Predictions for one configuration, e.g. outputs/.../*/final.json")
    parser.add_argument("--compare", action="append", default=[], help="Summarize another configuration separately (one quoted glob per group)")
    parser.add_argument("--output", type=Path, help="Save per-run reports, class names and confusion matrices")
    args = parser.parse_args()
    truth = {r["sample_id"]: r["label"] for r in records(args.dataset, "test")}
    names = labels(args.dataset)
    seen = set()

    def group(patterns):
        files = []
        for pat in patterns:
            paths = sorted(glob.glob(pat))
            if not paths:
                parser.error(f"No files for {pat}")
            for path in paths:
                full = Path(path).resolve()
                if full in seen:
                    parser.error(f"Repeated run file: {path}")
                seen.add(full)
                files.append(path)
        runs = [evaluate(read_json(path), truth, names) for path in files]
        return dict(files=files, runs=runs, summary=summarize(runs))

    result = group(args.files)
    print(json.dumps(result["summary"], indent=2))
    if args.compare:
        result["comparisons"] = []
        for pattern in args.compare:
            control = group([pattern])
            result["comparisons"].append(control)
            print(pattern, json.dumps(control["summary"], indent=2))
    if args.output:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
