"""Prompt assembly and voting shared by the 6_1 and 2_1 scripts."""
from collections import Counter
import json
import os

from building_code.config import Config


def final_instructions(prompt, definitions, references):
    """Keep the same task across controls, omitting only clauses for absent inputs."""
    parts = prompt["final_clauses"]
    mode = "pair" if references.get("auxiliary") else "primary" if references.get("primary") else "general"
    explanation = parts["explanation"] if references.get("confusion") else ""
    if "pair_others_rule" in parts:
        # Add the Building Codes guidance for 'others' when both reference labels are supplied.
        if mode == "pair":
            definitions = dict(definitions, others=definitions["others"] + parts["pair_others_rule"])
        task = prompt["final_steps"].format(
            scope=parts[mode + "_scope"], explanation=explanation,
            prediction_note=parts["prediction_note"] if mode != "general" else "")
    else:
        guidance = parts[mode + "_guidance"].format(explanation=explanation)
        task = prompt["final_steps"].format(guidance=guidance)
    return task, definitions


def messages(prompt, stage, text, examples, allowed, references):
    auxiliary = stage == "auxiliary"
    chinese = "direct" in prompt["definitions"]
    definitions = prompt.get("stage_definitions", {}).get(stage, prompt["definitions"])
    rule = prompt.get("stage_decision_rules", {}).get(stage, prompt["decision_rule"])
    if stage == "primary":
        task = "从所有类别中判断文本的类别。" if chinese else "Classify the text using all categories."
    elif auxiliary:
        note = prompt["confidence_note"] if references.get("confidence") is not None else ""
        task = prompt["auxiliary_steps"].format(confidence_note=note)
    else:
        task, definitions = final_instructions(prompt, definitions, references)
    field = "confusion" if auxiliary else "reason"
    if chinese:
        instruction = "仅从 allowed_labels 中选一个类别，只输出 JSON，说明须简短。"
    else:
        instruction = "Select one exact label from allowed_labels. Return only JSON with a brief explanation."
    payload = dict(task=task, definitions=definitions, decision_rule=rule,
                   demonstrations=[dict(text=r["text"], label=r["label"]) for r in prompt["fixed_examples"]],
                   examples=examples, **references, text=text, allowed_labels=allowed,
                   instruction=instruction, output_format={"label": "<label>", field: "<explanation>"})
    return [{"role": "system", "content": prompt["system"]},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def vote(generate, prompt, stage, text, examples, allowed, **references):
    context = messages(prompt, stage, text, examples, allowed, references)
    field = "confusion" if stage == "auxiliary" else "reason"
    choices = []
    attempts = 0
    for _ in range(Config.votes):
        for _ in range(1 + Config.retries):
            attempts += 1
            reply = generate(context)  # Transport or configuration errors must stop the run.
            try:
                obj = json.loads(reply)
                label, reason = obj["label"], obj[field]
                if label in allowed and isinstance(reason, str) and reason.strip():
                    choices.append((label, reason))
                    break
            except (ValueError, KeyError, TypeError):
                pass
        else:
            return dict(label=None, reason=None, votes=[x[0] for x in choices], attempts=attempts)
    votes = [x[0] for x in choices]
    counts = Counter(votes)
    winner = min(counts, key=lambda x: (-counts[x], x))
    return dict(label=winner, reason=next(s for c, s in choices if c == winner),
                votes=votes, attempts=attempts)


def generator(name, seed):
    """Use an OpenAI-compatible endpoint or the local Qwen/Llama checkpoint."""
    model_id = os.getenv(name.upper() + "_MODEL", Config.llms[name])
    url = os.getenv(name.upper() + "_URL")
    key = os.getenv(name.upper() + "_API_KEY")
    settings = dict(temperature=Config.temperature, top_p=Config.top_p)
    if url:
        import requests
        session = requests.Session()
        if key:
            session.headers["Authorization"] = "Bearer " + key

        def call_service(context):
            body = dict(model=model_id, messages=context, max_tokens=Config.max_tokens, **settings)
            reply = session.post(url, json=body, timeout=300)
            reply.raise_for_status()
            return reply.json()["choices"][0]["message"]["content"]
        return call_service
    if name == "deepseek":
        raise ValueError("Set DEEPSEEK_URL to the full chat completions endpoint")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(seed)
    cls = AutoModelForCausalLM
    if name == "llama":
        from transformers import MllamaForConditionalGeneration
        cls = MllamaForConditionalGeneration
    model = cls.from_pretrained(model_id, torch_dtype="auto", device_map="auto").eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    @torch.no_grad()
    def call_local(context):
        text = tokenizer.apply_chat_template(context, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False,
                           return_token_type_ids=False).to(model.device)
        output = model.generate(**inputs, do_sample=True, max_new_tokens=Config.max_tokens, **settings)
        return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return call_local
