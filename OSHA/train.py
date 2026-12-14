"""Train INSTRUCTOR with focal loss. Validation accuracy guides model selection, LR scheduling and early stopping."""
import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from building_code.config import Config as SharedConfig
from data_io import OUT, labels, records, write_json
import time
import random
import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score

from OSHA.focalloss import FocalLoss
from OSHA.utils import get_time_dif


class Config(object):
    def __init__(self):

        self.pretrained_path_instructor = os.getenv("INSTRUCTOR_MODEL", "hkunlp/instructor-base")
        self.learning_rate = 1e-4
        self.weight_decay = 1e-2
        self.random_seed = 42
        self.dropout_rate = 0.5
        self.batch_size = 4
        self.require_improvement = 600
        self.num_epochs = 30
        self.print_every = 20
        self.gamma = 3.0
        self.alpha = None

        self.label2id = {name: i for i, name in enumerate(labels("osha"))}
        self.output_dim = len(self.label2id)


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class TextDataset(Dataset):

    def __init__(self, rows, config, tokenizer):
        self.tokenizer = tokenizer
        self.labels = [config.label2id[row["label"]] for row in rows]
        self.texts = [row["text"] for row in rows]

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            text,
            return_tensors='pt',
            max_length=SharedConfig.max_len,
            padding='max_length',
            truncation=True
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long),
            'text': text
        }

    def __len__(self):
        return len(self.labels)

def build_dataloader(config, split, tokenizer, sampler=False):
    dataset = TextDataset(records("osha", split), config, tokenizer)

    if sampler:
        labels_tensor = torch.tensor(dataset.labels, dtype=torch.long)
        class_sample_count = torch.bincount(labels_tensor)
        weight_per_class = 1.0 / class_sample_count.float()
        samples_weight = weight_per_class[labels_tensor]
        sampler_ = WeightedRandomSampler(samples_weight, num_samples=len(samples_weight), replacement=True)
        loader = DataLoader(dataset, batch_size=config.batch_size, sampler=sampler_)
    else:
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    return loader

def evaluate(model, data_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    preds_list = []
    labels_list = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)


            outputs = model(input_ids, attention_mask)

            pred = outputs.argmax(dim=1)
            preds_list.extend(pred.cpu().numpy())
            labels_list.extend(labels.cpu().numpy())

    return accuracy_score(labels_list, preds_list), f1_score(
        labels_list, preds_list, average="weighted", zero_division=0)


def main():
    config = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.random_seed)
    config.random_seed = parser.parse_args().seed
    from OSHA.model import ClassificationModel
    directory = OUT / "osha" / "instructor" / str(config.random_seed)
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClassificationModel(config).to(device)
    train_loader = build_dataloader(config, "train", model.instructor.tokenizer, sampler=True)
    val_loader = build_dataloader(config, "val", model.instructor.tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=100)

    best_acc = -1
    history = []
    last_improve = 0
    total_batch = 0
    start_time = time.time()

    for epoch in range(config.num_epochs):
        print(f"Epoch [{epoch+1}/{config.num_epochs}]")
        model.train()
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = FocalLoss(gamma=config.gamma, alpha=config.alpha)(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if total_batch % config.print_every == 0:
                val_acc, val_f1 = evaluate(model, val_loader)
                history.append(dict(step=total_batch, val_accuracy=val_acc, val_weighted_f1=val_f1))
                model.train()
                if val_acc > best_acc:
                    best_acc = val_acc
                    last_improve = total_batch

                    torch.save(model.state_dict(), directory / "best_model.pt")
                    improve = "*"
                else:
                    improve = ""

                elapsed = time.time() - start_time
                msg = f"Iter:{total_batch}, Train Loss:{loss.item():.4f}, Validation Acc:{val_acc:.4f}, F1:{val_f1:.4f}, Time:{elapsed:.1f}s {improve}"
                print(msg)

                scheduler.step(val_acc)

            total_batch += 1

            if total_batch - last_improve > config.require_improvement:
                print("No improvement for a long time, auto-stopping...")
                break

        if total_batch - last_improve > config.require_improvement:
            break

    write_json(directory / "training.json", dict(vars(config), best_step=last_improve,
               val_accuracy=best_acc, history=history, duration=get_time_dif(start_time)))


if __name__ == "__main__":
    main()
