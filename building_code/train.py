import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import f1_score
from tqdm import tqdm

from building_code.config import Config
from building_code.dataset import Text_Classification_Dataset, FGM
from data_io import records, labels


def get_parameters(model, model_init_lr, multiplier, classifier_lr):
    # Include embeddings, pooler and classification head exactly once.
    groups = {}
    depth = model.config.num_hidden_layers
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "encoder.layer." in name:
            layer = int(name.split("encoder.layer.")[1].split(".")[0])
            lr = model_init_lr * multiplier ** (depth - 1 - layer)
        elif ".embeddings." in name:
            lr = model_init_lr * multiplier ** depth
        else:
            lr = classifier_lr
        groups.setdefault(lr, []).append(param)
    return [{"params": params, "lr": lr} for lr, params in groups.items()]


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    true_label, pred_label = [], []
    total_loss = 0.0
    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["label"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        true_label.extend(targets.tolist())
        pred_label.extend(logits.argmax(dim=1).tolist())
    return f1_score(true_label, pred_label, average="macro", zero_division=0), total_loss / len(true_label)


def train_and_evaluate_model(args, checkpoint, directory):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = labels(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def loader(split):
        rows = records(args.dataset, split)
        dataset = Text_Classification_Dataset(tokenizer, Config.max_len,
                    [r["text"] for r in rows], [names.index(r["label"]) for r in rows])
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train")

    train_loader, val_loader = loader("train"), loader("val")
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(names), id2label=dict(enumerate(names)),
        label2id={name: i for i, name in enumerate(names)}).to(device)
    parameters = get_parameters(model, args.lr, Config.layer_decay, args.lr)
    optimizer = AdamW(parameters, weight_decay=Config.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer,
                num_warmup_steps=int(Config.num_warmup_steps * total_steps),
                num_training_steps=total_steps)
    loss_fn = nn.CrossEntropyLoss().to(device)
    fgm = FGM(model)
    best_f1, best_loss, stale = -1, float("inf"), 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        for batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, targets)
            loss.backward()

            fgm.attack(epsilon=Config.epsilon)
            logits_adv = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss_adv = loss_fn(logits_adv, targets)
            loss_adv.backward()
            fgm.restore()

            nn.utils.clip_grad_norm_(model.parameters(), Config.max_grad_norm)
            optimizer.step()
            scheduler.step()

        val_f1, val_loss = evaluate(model, val_loader, device)
        history.append(dict(epoch=epoch + 1, val_macro_f1=val_f1, val_loss=val_loss))
        print(history[-1])
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch + 1
            model.save_pretrained(directory)
            tokenizer.save_pretrained(directory)
        # Early stopping never overwrites the macro-F1 checkpoint.
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
        else:
            stale += 1
            if stale >= Config.patience:
                break
    return dict(best_epoch=best_epoch, val_macro_f1=best_f1, history=history)
