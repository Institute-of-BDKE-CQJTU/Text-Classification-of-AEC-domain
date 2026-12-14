"""Fixed partitions. Only the evaluator needs the test targets."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = Path(os.getenv("AEC_OUTPUT", ROOT / "outputs")).resolve()
DATASETS = json.loads((DATA / "datasets.json").read_text(encoding="utf-8"))["datasets"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def labels(dataset):
    mapping = read_json(DATA / DATASETS[dataset]["label_map"])
    return [mapping[str(i)] for i in range(DATASETS[dataset]["num_classes"])]


def records(dataset, split, *, include_labels=True):
    path = DATA / DATASETS[dataset]["splits"][split]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    names = labels(dataset)
    if any(r["split"] != split or (include_labels and r["label"] not in names) or not r["text"].strip() for r in rows):
        raise ValueError(f"Bad sample in {path}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    if not include_labels:
        return [dict(sample_id=r["sample_id"], text=r["text"]) for r in rows]
    return rows


def queries(dataset):
    return {r["sample_id"]: r["text"] for r in records(dataset, "test", include_labels=False)}


def load_prompt(dataset):
    prompt = read_json(ROOT / "prompts" / (dataset + ".json"))
    train = {r["sample_id"]: r for r in records(dataset, "train")}
    demos = prompt["fixed_examples"]
    if sorted(x["label"] for x in demos) != sorted(labels(dataset)):
        raise ValueError("Expected one fixed training example per class")
    for x in demos:
        source = train[x["sample_id"]]
        if any(source[k] != x[k] for k in ("text", "label")):
            raise ValueError(f"Training example mismatch: {x['sample_id']}")
    return prompt


def check_data():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    for ds in DATASETS:
        splits = [records(ds, s) for s in ("train", "val", "test")]
        ids = [r["sample_id"] for rows in splits for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Overlapping IDs in {ds}")
        held_out = {r["text"] for rows in splits[1:] for r in rows}
        demos = load_prompt(ds)["fixed_examples"]
        if any(x["text"] in held_out for x in demos):
            raise ValueError(f"Held-out text in {ds} demonstrations")
        print(ds, "train/val/test", *map(len, splits), "verified demos", len(demos))


if __name__ == "__main__":
    check_data()
