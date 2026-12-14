"""Select class-wise examples by training ID. The alpha sweep reads validation data only."""
import argparse
import os
import time

import numpy as np

from building_code.config import Config
from data_io import DATASETS, OUT, labels, queries, records, write_json

METHODS = ("dual", "minilm", "jina", "random")


def normalize_scores(scores):
    low, high = scores.min(), scores.max()
    if low == high:
        return np.ones_like(scores)
    return (scores - low) / (high - low)


def embeddings(texts, encoder):
    if encoder == "minilm":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(Config.minilm)
        vectors = model.encode(texts, batch_size=32, show_progress_bar=True)
    else:
        import requests
        url = os.getenv("JINA_URL", "https://api.jina.ai/v1/embeddings")
        key = os.getenv("JINA_API_KEY")
        if not key and "JINA_URL" not in os.environ:
            raise ValueError("Set JINA_API_KEY or a local JINA_URL before requesting embeddings")
        headers = {"Authorization": "Bearer " + key} if key else {}
        vectors = []
        for i in range(0, len(texts), 32):
            batch = texts[i:i+32]
            body = dict(model=Config.jina, task="text-matching", late_chunking=False,
                        dimensions=1024, embedding_type="float", input=batch)
            response = requests.post(url, json=body, headers=headers, timeout=180)
            response.raise_for_status()
            items = sorted(response.json()["data"], key=lambda r: r["index"])
            if [x["index"] for x in items] != list(range(len(batch))):
                raise ValueError("Jina returned incomplete or duplicate indices")
            vectors.extend(x["embedding"] for x in items)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != len(texts) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embeddings")
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def similarities(train, texts, method):
    result = {}
    if method != "random":
        for enc in ("minilm", "jina"):
            if method in ("dual", enc):
                matrix = embeddings([r["text"] for r in train] + texts, enc)
                result[enc] = matrix[len(train):] @ matrix[:len(train)].T
    return result


def select(train, names, ids, scores, k, alpha=Config.alpha, seed=Config.seed, targets=None):
    rng = np.random.default_rng(seed)
    pools = {c: np.array([i for i, row in enumerate(train) if row["label"] == c]) for c in names}
    results, margins = {}, []
    for i, sample in enumerate(ids):
        selected, maxima, means = {}, {}, {}
        for label, pool in pools.items():
            if len(pool) < k:
                raise ValueError(f"Too few training examples for {label}")
            if scores:
                norm = {enc: normalize_scores(values[i, pool]) for enc, values in scores.items()}
                if len(norm) == 2:
                    fused = alpha * norm["minilm"] + (1 - alpha) * norm["jina"]
                else:
                    fused = next(iter(norm.values()))
                top = np.argsort(-fused, kind="stable")[:k]
                maxima[label] = float(fused[top[0]])
                means[label] = float(fused[top].mean())
            else:
                top = rng.choice(len(pool), k, replace=False)
            selected[label] = [train[pool[j]]["sample_id"] for j in top]
        results[sample] = selected
        if targets is not None:
            gold = targets[sample]
            margins.append([d[gold] - max(d[c] for c in names if c != gold) for d in (maxima, means)])
    if targets is None:
        return results
    margins = np.array(margins)
    return dict(alpha=alpha, strict_max_pct=float(100 * (margins[:, 0] > 0).mean()),
                top_k_mean_pct=float(100 * (margins[:, 1] > 0).mean()),
                margin_sum=float(margins[:, 1].sum()))


def main(dataset="building_codes"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=dataset)
    parser.add_argument("--method", choices=METHODS, default="dual")
    parser.add_argument("--sweep", action="store_true", help="Table 15, Building Codes validation only")
    parser.add_argument("--seed", type=int, default=Config.seed, help="Random retrieval seed")
    args = parser.parse_args()
    ds = args.dataset
    if args.sweep and (ds != "building_codes" or args.method != "dual"):
        parser.error("--sweep uses dual embeddings on Building Codes only")
    start = time.monotonic()
    train = records(ds, "train")
    if args.sweep:
        val = records(ds, "val")
        texts = {r["sample_id"]: r["text"] for r in val}
        targets = {r["sample_id"]: r["label"] for r in val}
    else:
        texts = queries(ds)
    sims = similarities(train, list(texts.values()), args.method)
    params = (train, labels(ds), texts, sims, max(Config.k[ds]))
    if args.sweep:
        output = [select(*params, alpha=i / 10, targets=targets) for i in range(11)]
        path = OUT / ds / "val_alpha.json"
    else:
        output = select(*params, seed=args.seed)
        path = OUT / ds / "retrieval" / (args.method + ".json")
    write_json(path, output)
    write_json(path.with_suffix(".info.json"), dict(vars(args), seconds=time.monotonic() - start,
               minilm=Config.minilm, jina=Config.jina, alpha=Config.alpha))
    print(path)


if __name__ == "__main__":
    main()
