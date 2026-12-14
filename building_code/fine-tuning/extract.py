"""Prepare fixed Alpaca splits or import a LLaMA-Factory prediction file in test order."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_io import OUT, load_prompt, records, write_json, queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ds = "building_codes"
    if args.predictions:
        if not args.output:
            parser.error("--predictions requires --output")
        texts = queries(ds)
        rows = [json.loads(s) for s in args.predictions.read_text(encoding="utf-8").splitlines()]
        if len(rows) != len(texts):
            raise ValueError("Expected one prediction per test sample in fixed order")
        results = {}
        for (sample, text), row in zip(texts.items(), rows):
            if text not in row["prompt"]:
                raise ValueError(f"Check SFT test order and truncation at {sample}")
            results[sample] = dict(prediction=row["predict"].strip().lower())
        write_json(args.output, results)
        return
    directory = OUT / ds / "sft"
    prompt = load_prompt(ds)
    instruction = "请对建筑规范文本分类，只输出以下类别名称之一。" + "、".join(prompt["definitions"])
    info = {}
    for split in ("train", "val", "test"):
        name = "aec_" + split
        rows = [dict(instruction=instruction, input=r["text"], output=r["label"] if split != "test" else "")
                for r in records(ds, split, include_labels=split != "test")]
        write_json(directory / (name + ".json"), rows)
        info[name] = dict(file_name=name + ".json")
    write_json(directory / "dataset_info.json", info)


if __name__ == "__main__":
    main()
