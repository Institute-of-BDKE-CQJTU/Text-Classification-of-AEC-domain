"""Offline checks for the evaluation protocol. No checkpoints or services required."""
import json
import unittest

import numpy as np

from data_io import DATASETS, check_data, load_prompt
from evaluation import evaluate, summarize
from inference import predict_stage
from llm import messages, vote
from retrieval import select


class ProtocolTest(unittest.TestCase):
    def test_partitions_and_demonstrations(self):
        check_data()

    def test_top_k_and_strict_ties(self):
        # A wins the top-2 mean but would lose if the entire class were averaged.
        train = [dict(sample_id=str(i), label="A" if i < 4 else "B") for i in range(8)]
        sims = {"minilm": np.array([[1., .9, 0., 0., 1., .8, .8, 0.]])}
        result = select(train, ["A", "B"], ["x"], sims, 2, targets={"x": "A"})
        self.assertEqual(result["strict_max_pct"], 0)
        self.assertEqual(result["top_k_mean_pct"], 100)
        self.assertAlmostEqual(result["margin_sum"], .05)

    def test_retry_vote_and_explanation(self):
        prompt = load_prompt("building_codes")
        replies = iter(json.dumps(dict(label=c, confusion=str(i)))
                       for i, c in enumerate(["direct", "general", "term", "term"]))
        answer = vote(lambda _: next(replies), prompt, "auxiliary", "x", {},
                      ["general", "term"], primary="direct")
        self.assertEqual((answer["label"], answer["reason"], answer["attempts"]), ("term", "2", 4))
        invalid = vote(lambda _: "bad", prompt, "final", "x", {}, ["direct"])
        self.assertIsNone(invalid["label"])
        self.assertEqual(invalid["attempts"], 3)

    def test_final_label_space_and_controls(self):
        prompt = load_prompt("building_codes")
        pair = dict(primary="direct", auxiliary="general", confusion="ambiguous")
        train = {r["sample_id"]: r for r in prompt["fixed_examples"]}
        pool = {r["label"]: [i] for i, r in train.items()}
        scores = dict.fromkeys(pool, 0.)
        scores.update(direct=.4, general=.1, term=.5)
        seen = []
        def generate(messages):
            seen.append(json.loads(messages[-1]["content"]))
            return '{"label":"term","reason":"definition"}'
        def decide(combo, mode):
            return predict_stage("final", combo, mode, "x", scores, pair, pool,
                                 train, prompt, (1, 1), generate)["label"]
        self.assertEqual(decide("sbb", "full"), "term")
        full = seen[-1]
        self.assertEqual(full["confusion"], "ambiguous")
        self.assertEqual(decide("sbb", "no_explanation"), "term")
        self.assertNotIn("confusion", seen[-1])
        self.assertEqual(decide("sbb", "single_llm"), "term")
        self.assertEqual(seen[-1]["examples"], full["examples"])
        self.assertTrue({"primary", "auxiliary", "confusion"}.isdisjoint(seen[-1]))
        self.assertEqual(decide("sbs", "full"), "direct")
        self.assertEqual(decide("ss", "full"), "term")

    def test_id_alignment_and_invalid_predictions(self):
        rows = {"x": dict(primary="a", auxiliary="b", prediction="c"),
                "y": dict(primary="b", auxiliary="a", prediction=None)}
        report = evaluate(rows, {"y": "b", "x": "c"}, ["a", "b", "c"])
        self.assertEqual(report["accuracy"], .5)
        self.assertEqual(report["coverage"], .5)
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(sum(map(sum, report["confusion_matrix"])), 2)
        with self.assertRaises(ValueError):
            evaluate(rows, {"x": "c"}, ["a", "b", "c"])

    def test_matched_ablation_prompts(self):
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                prompt = load_prompt(dataset)
                labels = list(prompt["definitions"])
                train = {r["sample_id"]: r for r in prompt["fixed_examples"]}
                pool = {r["label"]: [i] for i, r in train.items()}
                pair = dict(primary=labels[0], auxiliary=labels[1], confusion="example explanation")
                captured = []

                def generate(context):
                    captured.append(context)
                    return json.dumps(dict(label=labels[-1], reason="ok"))

                def task(mode, combo="sbb", prior=pair):
                    captured.clear()
                    predict_stage("final", combo, mode, "text", None, prior, pool,
                                  train, prompt, (1, 1), generate)
                    self.assertEqual(len(captured), 3)
                    self.assertTrue(all(c == captured[0] for c in captured))
                    self.assertEqual(captured[0][0]["content"], prompt["system"])
                    return json.loads(captured[0][1]["content"])

                full = task("full")
                no_explanation = task("no_explanation")
                expected = dict(full)
                del expected["confusion"]
                expected["task"] = full["task"].replace(prompt["final_clauses"]["explanation"], "")
                self.assertEqual(no_explanation, expected)
                # With the same pair, a PLM auxiliary and PLM Top-2 use the same judge.
                plm = dict(pair, confusion=None)
                self.assertEqual(task("plm_top2", prior=plm), expected)
                self.assertEqual(task("full", "ssb", plm), expected)
                single = task("single_llm")
                two = task("full", "sb", {"primary": labels[0]})
                self.assertEqual(single["examples"], full["examples"])
                self.assertTrue({"primary", "auxiliary", "confusion"}.isdisjoint(single))
                self.assertNotRegex(single["task"], "参考类别|前序预测|reference prediction|primary prediction")
                self.assertEqual(two["primary"], labels[0])
                self.assertNotIn("auxiliary", two)
                for payload in (two, single):
                    self.assertNotRegex(payload["task"], "混淆点|confusion explanation|[{}]")
                    self.assertEqual(payload["definitions"], prompt.get("stage_definitions", {}).get(
                        "final", prompt["definitions"]))
                    for key in ("text", "decision_rule", "demonstrations", "allowed_labels",
                                "instruction", "output_format"):
                        self.assertEqual(payload[key], full[key])

    def test_auxiliary_confidence_is_optional(self):
        for dataset in DATASETS:
            prompt = load_prompt(dataset)
            labels = list(prompt["definitions"])
            def auxiliary(**refs):
                context = messages(prompt, "auxiliary", "text", {}, labels[1:],
                                   dict(primary=labels[0], **refs))
                return json.loads(context[-1]["content"])
            plain = auxiliary()
            scored = auxiliary(confidence=0.75)
            self.assertNotRegex(plain["task"], "相似度|置信度|similarity|confidence")
            self.assertEqual(scored.pop("confidence"), 0.75)
            self.assertEqual(scored.pop("task"), plain.pop("task") + prompt["confidence_note"])
            self.assertEqual(scored, plain)

    def test_run_summary(self):
        report = summarize([dict(score=x) for x in (1, 2, 3)])
        self.assertEqual(report["score"], {"mean": 2, "sample_sd": 1})
        self.assertIsNone(summarize([dict(score=1)])["score"]["sample_sd"])


if __name__ == "__main__":
    unittest.main()
