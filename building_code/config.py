"""Settings shared by the three datasets. Paths may also be local checkpoints."""
import os


class Config:
    seed = 2024
    num_runs = 5
    max_len = 512
    batch_size = 32
    epochs = 20
    lr = 3e-5
    weight_decay = 0.01
    num_warmup_steps = 0.1
    layer_decay = 0.95
    max_grad_norm = 1.0
    epsilon = 1.0
    patience = 5
    backbones = {
        "zh": {"bert": "hfl/chinese-bert-wwm", "roberta": "hfl/chinese-roberta-wwm-ext"},
        "en": {"bert": "google-bert/bert-base-uncased", "roberta": "FacebookAI/roberta-base"},
    }
    # Examples per class in auxiliary and final prediction.
    k = {"building_codes": (5, 5), "osha": (2, 3), "fire_door": (5, 5)}
    alpha = 0.5
    minilm = os.getenv("MINILM_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    jina = os.getenv("JINA_MODEL", "jina-embeddings-v3")
    temperature = 0.7
    top_p = 0.9
    max_tokens = 512
    votes = 3
    retries = 2
    llms = {"qwen": "Qwen/Qwen2.5-32B-Instruct",
            "llama": "meta-llama/Llama-3.2-11B-Vision-Instruct",
            "deepseek": "deepseek-reasoner"}


def backbone(dataset, model):
    language = "zh" if dataset == "building_codes" else "en"
    return os.getenv(f"{language}_{model}".upper() + "_MODEL", Config.backbones[language][model])
