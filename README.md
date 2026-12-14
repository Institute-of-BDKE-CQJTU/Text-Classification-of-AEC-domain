# Text Classification of AEC Domain

Code for **A Multi-model Collaborative Text Classification Approach for the Architecture, Engineering and Construction Domain**.

The framework combines a pretrained classifier, example retrieval and large language models to classify building code provisions, workplace accident reports and fire door defect descriptions. The scripts use fixed training, validation and test partitions and generate predictions and evaluation reports for each run.

## Environment and offline checks

Run commands from the repository root. The study used Python 3.8, CUDA 12.4 and two 48 GB RTX A6000 GPUs. The pins in [requirements.txt](requirements.txt) are a reference installation for Python 3.8. Use a separate environment for LLaMA-Factory.

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python data_io.py
python -m unittest -v test_protocol
```

The first check verifies file hashes, split IDs and demonstrations using the standard library. The tests also exercise retrieval, voting, label constraints, metrics and run summaries without any model calls.

## Data

| Dataset argument | Train | Validation | Test | Classes | Primary | Examples per class, auxiliary / final |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `building_codes` | 1160 | 142 | 148 | 7 | RoBERTa | 5 / 5 |
| `osha` | 623 | 156 | 262 | 11 | INSTRUCTOR | 2 / 3 |
| `fire_door` | 2526 | 842 | 843 | 8 | RoBERTa | 5 / 5 |

### Dataset sources

Download the original datasets from the following public repositories.

- **Building Codes (Chinese)** — Download the seven class-specific text files from the [CivilRules dataset on GitHub](https://github.com/SkydustZ/Text-Classification-Based-Approach-for-Evaluating-and-Enhancing-Machine-Interpretability-of-Building/tree/main/CivilRules/dataset). The study retained all 1,450 provisions and kept identical normalized texts in the same split.
- **OSHA Accident Reports (English)** — Download [`tagged1000.xlsx` from GitHub](https://github.com/safetyhub/OSHA_Acc/blob/master/tagged1000.xlsx). The workbook contains 1,000 reports. The study added 41 synthetic reports before splitting the data, including 10 in the test set.
- **Fire Door Defects (Korean and English)** — Download `training.xlsx`, `validation.xlsx` and `test.xlsx` from Seunghyeon Wang’s [Text Data for Fire Door Defect Detection (Figshare, 2024)](https://doi.org/10.6084/m9.figshare.27281139.v1). The study used the English descriptions, retained the original splits, excluded one empty training record and corrected nine labels (six training, one validation and two test).


## Model preparation

[Shared settings](building_code/config.py) and [OSHA settings](OSHA/train.py) specify the defaults. Environment variables can point to local model directories or deployment names. Keep credentials outside the repository.

| Component | Checkpoint or service alias | Override |
| --- | --- | --- |
| Chinese BERT / RoBERTa | `hfl/chinese-bert-wwm` / `hfl/chinese-roberta-wwm-ext` | `ZH_BERT_MODEL` / `ZH_ROBERTA_MODEL` |
| English BERT / RoBERTa | `google-bert/bert-base-uncased` / `FacebookAI/roberta-base` | `EN_BERT_MODEL` / `EN_ROBERTA_MODEL` |
| INSTRUCTOR | `hkunlp/instructor-base` | `INSTRUCTOR_MODEL` |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` | `MINILM_MODEL` |
| Jina | `jina-embeddings-v3`, text-matching, 1024 dimensions | `JINA_MODEL` |
| Qwen | `Qwen/Qwen2.5-32B-Instruct` | `QWEN_MODEL` |
| Llama | `meta-llama/Llama-3.2-11B-Vision-Instruct` | `LLAMA_MODEL` |
| DeepSeek-R1 | `deepseek-reasoner` is a configurable service alias | `DEEPSEEK_MODEL` |

For dual or Jina retrieval, set `JINA_URL` to a compatible embeddings endpoint, or set `JINA_API_KEY` to use the Jina API. The service receives the texts to embed. Qwen and Llama load locally by default. To use a local inference server, set `QWEN_URL` or `LLAMA_URL` to the full OpenAI-compatible chat completions URL and configure the corresponding model name. DeepSeek requires `DEEPSEEK_URL`. Each service accepts an optional `<NAME>_API_KEY`. The paper's intranet service is private. Record the deployed checkpoint when running a service.

All outputs go under `outputs/` or the directory specified by `AEC_OUTPUT`. Use a fresh directory when changing model snapshots or settings. Reusing the same configuration and seed replaces the corresponding files.

## 1. Train and predict primary classes

The following example runs the Building Codes experiments. Substitute `fire_door` for the English defect data. For the BERT and RoBERTa baselines, run each dataset with each value of `--model`.

```bash
python building_code/master.py --dataset building_codes --model roberta
python building_code/test.py --dataset building_codes --model roberta
python fire_door/train.py --model roberta
python fire_door/test.py --model roberta
python OSHA/train.py
python OSHA/test.py
```

BERT and RoBERTa train independently for five seeds by default. Training uses 512 tokens, up to 20 epochs, batch size 32, AdamW at 3e-5, weight decay 0.01, warmup fraction 0.1, linear decay, layer decay 0.95, gradient clipping at 1.0 and FGM with epsilon 1.0. Validation macro-F1 selects the saved checkpoint. Validation loss controls early stopping with patience 5.

OSHA INSTRUCTOR trains once using inverse-frequency sampling, dropout 0.5, focal loss with gamma 3, batch size 4, learning rate 1e-4 and up to 30 epochs. Validation accuracy controls checkpoint selection and learning-rate scheduling. Run `python building_code/master.py --dataset osha --model bert` and the matching test command for a separately trained English baseline.

The test commands save one `predictions.json` per checkpoint, including all class probabilities. The default starting seed is 2024 for BERT and RoBERTa and 42 for INSTRUCTOR. Use the same `--seed` for training and testing. For BERT and RoBERTa, also match the number of runs. For a short run, pass `--runs 1` to the BERT/RoBERTa commands and to inference.

## 2. Select examples

```bash
python retrieval.py --dataset building_codes --sweep
python retrieval.py --dataset building_codes --method dual
python retrieval.py --dataset osha --method dual
python retrieval.py --dataset fire_door --method dual
```

The optional sweep computes Table 15 diagnostics on 142 validation examples only. Similarities are min-max normalized within each class before fusion. The strict maximum uses a strict inequality, so tied class maxima at either endpoint give zero. The mean and margin use the five highest scores in each class. Test retrieval fixes alpha at 0.5. For Table 16, use `minilm`, `jina`, `dual` or `random` in both retrieval and inference. Random retrieval samples without replacement using the specified seed. Save the resulting pool once and reuse it across runs.

## 3. Run collaborative inference

```bash
python inference.py --dataset building_codes --model deepseek
python inference.py --dataset osha --model qwen
python fire_door/predict.py --model deepseek
```

The default combination is `sbb`. The five repetitions use one frozen primary classifier (`--primary-seed`) and one retrieval file. The local generation seed starts at `--seed 2024` and increments per run. A remote server controls its own randomness. The default sampling parameters are temperature 0.7, top-p 0.9 and 512 new tokens.

[llm.py](llm.py) assembles the actual messages using the selected JSON template. The auxiliary LLM excludes the primary class and returns `label` and `confusion`. The final LLM receives examples for the two reference classes and can select any defined class, returning `label` and `reason`. Each stage votes over three responses. A three-way tie uses lexical label order. The first explanation supporting the winner is used. Each invalid response has up to two retries. An unresolved response leaves the sample in the denominator as incorrect. Transport failures stop the run.

Use `--stage primary`, `--stage auxiliary` or `--stage final` to run a stage separately. The `7_1`, `6_1` and `2_1` scripts run these stages, respectively. A stage can reuse preceding files in the same run directory. The default `--stage all` recomputes all stages.

### Controls and stage ablations

| Tables | Options |
| --- | --- |
| 6, 7, 10, 13 | `--combo b --model deepseek` for the standalone LLM or `--combo sbb` for collaboration |
| 18 | `--model qwen --combo` followed by `sss`, `ssb`, `sbs`, `sbb`, `bss`, `bsb`, `bbs` or `bbb` |
| 19 | `--model qwen --combo` followed by `s`, `b`, `ss`, `sb`, `bs`, `bb` or `sbb` |
| 20 | `--model deepseek --combo sbb --ablation` followed by `full`, `plm_top2`, `no_explanation` or `single_llm` |

Each letter specifies one stage in order. `s` uses the frozen PLM scores and `b` uses the selected LLM. An auxiliary PLM masks the primary class and supplies no explanation. A three-stage final PLM chooses the better-scoring member of the pair. In two-stage runs, the second model decides over all classes. Fully deterministic PLM-only combinations run once.

Run the full configuration first. The last two controls reuse its saved per-run reference examples. The single LLM sees the example texts and their class labels without the preceding predictions or explanation.

```bash
python inference.py --dataset building_codes --model deepseek --ablation plm_top2
python inference.py --dataset building_codes --model deepseek --ablation no_explanation
python inference.py --dataset building_codes --model deepseek --ablation single_llm
```

## 4. Evaluate predictions

```bash
python evaluation.py --dataset building_codes 'outputs/building_codes/roberta/*/predictions.json'
python evaluation.py --dataset building_codes 'outputs/building_codes/sbb-deepseek-dual-full-p2024/*/auxiliary.json'
python evaluation.py --dataset building_codes 'outputs/building_codes/sbb-deepseek-dual-full-p2024/*/final.json' \
  --compare 'outputs/building_codes/sbb-deepseek-dual-plm_top2-p2024/*/final.json' \
  --compare 'outputs/building_codes/sbb-deepseek-dual-no_explanation-p2024/*/final.json' \
  --compare 'outputs/building_codes/sbb-deepseek-dual-single_llm-p2024/*/final.json' \
  --output outputs/building_codes/table20.json
```

Use one complete file per run. A one-stage run writes `primary.json`. Auxiliary coverage is the fraction of samples whose true label belongs to the primary–auxiliary pair. The final metrics use accuracy and support-weighted precision, recall and F1. Scores are fractions. Multiply by 100 for percentages. Reports contain individual runs, class names, confusion matrices (true rows, predicted columns), means and sample SDs. An extra invalid column and row appear when needed.

Use one `--compare` argument per additional baseline or ablation. Each configuration has its own files, run metrics and summary. The JSON report lists the additional configurations under `comparisons` in command-line order. For a single run, `sample_sd` is null.

## SFT baselines for Table 17

Run `python building_code/fine-tuning/extract.py` to export the fixed Alpaca files and registry to `outputs/building_codes/sft/`. In LLaMA-Factory use `aec_train` for training, `aec_val` for validation and `aec_test` for ordered generation. Use the Instruct variants of Llama 3.1 8B, Qwen 2.5 32B and Llama 3.3 70B with their respective chat templates.

Train five independent repetitions per model. Use LoRA rank 8, alpha 16, dropout 0.05, 3 epochs, micro-batch 2, gradient accumulation 8, cutoff 512, AdamW at 5e-5, weight decay 0.01, warmup 0.1, linear decay, maximum gradient norm 1.0 and bfloat16. Select by validation loss. Apply post-training quantization and use greedy decoding. Record the quantization and parallelism used. Import each ordered generation file with `python building_code/fine-tuning/extract.py --predictions generated_predictions.jsonl --output outputs/building_codes/sft/run1.json`. The importer checks sample count and prompt order.

## Use

For academic and research purposes. Consult the respective dataset and model providers for terms of use.
