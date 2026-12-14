"""Run one to three prediction stages using a frozen primary classifier and example pool."""
import argparse
import os
import time
from itertools import product

from building_code.config import Config
from data_io import DATASETS, OUT, labels, load_prompt, queries, read_json, records, write_json
from llm import generator, vote
from retrieval import METHODS


def example_texts(pool, train, categories, k):
    examples = {}
    for c in categories:
        ids = pool[c][:k]
        if len(set(ids)) != k or any(train[i]["label"] != c for i in ids):
            raise ValueError(f"Bad training retrieval for {c}")
        examples[c] = [train[i]["text"] for i in ids]
    return examples


def predict_stage(stage, combo, ablation, text, scores, previous, pool, train, prompt, k, generate):
    names = list(prompt["definitions"])
    pair = [previous.get("primary"), previous.get("auxiliary")]
    if stage != "primary" and (not pair[0] or (stage == "final" and len(combo) == 3 and not pair[1])):
        return dict(label=None, reason=None, attempts=0, votes=[])
    allowed = [c for c in names if stage != "auxiliary" or c != pair[0]]
    position = {"primary": 0, "auxiliary": 1, "final": -1}[stage]
    if combo[position] == "s" or (stage == "auxiliary" and ablation == "plm_top2"):
        # Auxiliary PLM masks the primary. Only a three-stage final PLM masks non-pair labels.
        candidates = pair if stage == "final" and len(combo) == 3 else allowed
        label = max(candidates, key=scores.__getitem__)
        return dict(label=label, confidence=scores[label], reason=None)

    references, examples = {}, {}
    if stage == "auxiliary":
        examples = example_texts(pool, train, allowed, k[0])
        references["primary"] = pair[0]
        if previous.get("confidence") is not None:
            references["confidence"] = previous["confidence"]
    if stage == "final":
        # In three-stage runs, the pair determines the example classes. All labels remain eligible.
        categories = pair if len(combo) == 3 else names
        source = previous.get("reference_examples", pool)
        examples = example_texts(source, train, categories, k[1])
        if ablation != "single_llm":
            references["primary"] = pair[0]
            if len(combo) == 3:
                references["auxiliary"] = pair[1]
            if ablation == "full" and previous.get("confusion"):
                references["confusion"] = previous["confusion"]
    return vote(generate, prompt, stage, text, examples, allowed, **references)


def run(args, seed, texts, train, prompt, scores, pools, generate):
    ds, combo = args.dataset, args.combo
    def directory(mode):
        tag = f"{combo}-{args.model}-{args.method}-{mode}-p{args.primary_seed}"
        return OUT / ds / tag / str(seed)

    path = directory(args.ablation)
    stages = {1: ["primary"], 2: ["primary", "final"], 3: ["primary", "auxiliary", "final"]}[len(combo)]
    rows = {sample: {} for sample in texts}
    if args.ablation in ("single_llm", "no_explanation"):
        # Freeze the exact per-run pair and examples from the matched full run.
        rows = read_json(directory("full") / "auxiliary.json")
        stages = ["final"]
    elif args.stage != "all":
        # Per-stage entry points can start from the nearest completed stage.
        stages = stages[:stages.index(args.stage) + 1]
        for index in reversed(range(len(stages) - 1)):
            source = path / (stages[index] + ".json")
            if source.exists():
                rows = read_json(source)
                stages = stages[index + 1:]
                break
    if rows.keys() != texts.keys():
        raise ValueError("Incomplete or mismatched preceding stage")
    for stage in stages:
        start = time.monotonic()
        for sample, text in texts.items():
            row = rows[sample]
            result = predict_stage(stage, combo, args.ablation, text, scores.get(sample), row,
                                   pools.get(sample), train, prompt, Config.k[ds], generate)
            row[stage] = result["label"]
            if stage == "primary":
                row["confidence"] = result.get("confidence")
            if stage == "auxiliary":
                row["confusion"] = result["reason"]
                if combo[-1] == "b" and row["auxiliary"]:
                    row["reference_examples"] = {
                        c: pools[sample][c][:Config.k[ds][1]] for c in (row["primary"], row["auxiliary"])
                    }
            if stage == "final" and args.ablation == "single_llm":
                rows[sample] = row = dict(final=result["label"],
                                          reference_examples=row.get("reference_examples", {}))
            if stage == "final" and args.ablation == "no_explanation":
                row.pop("confusion", None)
                row.pop("auxiliary_details", None)
            row[stage + "_details"] = result
            if stage == "final" or len(combo) == 1:
                row["prediction"] = result["label"]
        write_json(path / (stage + ".json"), rows)
        info = dict(vars(args), seed=seed, stage=stage, seconds=time.monotonic() - start,
                    model_id=os.getenv(args.model.upper() + "_MODEL", Config.llms[args.model]),
                    prompt_version=prompt["version"], k=Config.k[ds], votes=Config.votes,
                    temperature=Config.temperature, top_p=Config.top_p, max_tokens=Config.max_tokens)
        write_json(path / (stage + ".info.json"), info)
        print(path / (stage + ".json"))


def main(dataset="building_codes", combo="sbb", model="deepseek", stage="all"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=dataset)
    parser.add_argument("--model", default=model, choices=Config.llms)
    parser.add_argument("--combo", default=combo, choices=["".join(p) for n in (1, 2, 3)
                        for p in product("sb", repeat=n)], help="s = PLM, b = LLM")
    parser.add_argument("--method", choices=METHODS, default="dual")
    parser.add_argument("--ablation", choices=["full", "plm_top2", "no_explanation", "single_llm"],
                        default="full")
    parser.add_argument("--stage", choices=["all", "primary", "auxiliary", "final"], default=stage)
    parser.add_argument("--primary-seed", type=int, help="Frozen PLM run, unchanged across repetitions")
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--runs", type=int, default=Config.num_runs)
    args = parser.parse_args()
    ds, combo = args.dataset, args.combo
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.ablation != "full" and (combo != "sbb" or args.stage != "all"):
        parser.error("Mechanism controls use --combo sbb --stage all")
    if (args.stage == "auxiliary" and len(combo) != 3) or (args.stage == "final" and len(combo) < 2):
        parser.error("The requested stage is absent from the model combination")
    if args.primary_seed is None:
        args.primary_seed = 42 if ds == "osha" else Config.seed
    texts, prompt = queries(ds), load_prompt(ds)
    train = {r["sample_id"]: r for r in records(ds, "train")}
    plm = "instructor" if ds == "osha" else "roberta"
    scores, pools = {}, {}
    if "s" in combo:
        primary = read_json(OUT / ds / plm / str(args.primary_seed) / "predictions.json")
        scores = {sample: row["scores"] for sample, row in primary.items()}
        expected = set(labels(ds))
        if scores.keys() != texts.keys() or any(set(s) != expected for s in scores.values()):
            raise ValueError("Frozen PLM scores and fixed split disagree")
    if "b" in combo[1:]:
        pools = read_json(OUT / ds / "retrieval" / (args.method + ".json"))
        if pools.keys() != texts.keys():
            raise ValueError("Retrieval and fixed split disagree")
    if "b" not in combo:
        args.runs = 1
    backend = None

    def generate(context):
        nonlocal backend
        if backend is None:
            backend = generator(args.model, seed)
        return backend(context)

    for seed in range(args.seed, args.seed + args.runs):
        if backend is not None and not os.getenv(args.model.upper() + "_URL"):
            from transformers import set_seed
            set_seed(seed)
        run(args, seed, texts, train, prompt, scores, pools, generate)


if __name__ == "__main__":
    main()
