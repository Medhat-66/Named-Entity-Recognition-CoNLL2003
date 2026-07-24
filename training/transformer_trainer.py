import time
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from evaluation.metrics import compute_seqeval_metrics
from training.early_stopping import EarlyStopping
from utils.config import CONFIG

class TransformerTrainer:

    def __init__(self, model: nn.Module, device: torch.device, num_training_steps: int, learning_rate: float=CONFIG.learning_rate_transformer) -> None:
        self.model = model.to(device)
        self.device = device
        self.id2label = CONFIG.id2label
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=CONFIG.weight_decay)
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, num_warmup_steps=int(CONFIG.warmup_ratio * num_training_steps), num_training_steps=num_training_steps)
        self.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        self.history = {'train_loss': [], 'val_loss': [], 'val_f1': []}

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        progress = tqdm(dataloader, desc='[DistilBERT] Training', leave=False)
        for batch in progress:
            self.optimizer.zero_grad()
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), CONFIG.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())
        return total_loss / max(len(dataloader), 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict:
        self.model.eval()
        total_loss = 0.0
        all_true, all_pred = ([], [])
        for batch in tqdm(dataloader, desc='[DistilBERT] Evaluating', leave=False):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            predictions = outputs.logits.argmax(dim=-1)
            for pred_seq, label_seq in zip(predictions.tolist(), labels.tolist()):
                cur_true, cur_pred = ([], [])
                for p, l in zip(pred_seq, label_seq):
                    if l == -100:
                        continue
                    cur_true.append(self.id2label[l])
                    cur_pred.append(self.id2label[p])
                all_true.append(cur_true)
                all_pred.append(cur_pred)
            total_loss += loss.item()
        metrics = compute_seqeval_metrics(all_true, all_pred)
        metrics['loss'] = total_loss / max(len(dataloader), 1)
        return metrics

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, num_epochs: int=CONFIG.num_epochs, checkpoint_dir: Optional[str]=None) -> Dict:
        early_stopper = EarlyStopping(patience=CONFIG.early_stopping_patience, mode='max')
        best_f1 = -1.0
        start_time = time.time()
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            val_f1 = val_metrics['overall_f1']
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_f1'].append(val_f1)
            print(f"Epoch {epoch}/{num_epochs} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | val_f1={val_f1:.4f}")
            if val_f1 > best_f1:
                best_f1 = val_f1
                if checkpoint_dir:
                    self.model.save_pretrained(checkpoint_dir)
            if early_stopper.step(val_f1):
                print(f'Early stopping triggered at epoch {epoch}.')
                break
        self.history['training_time_seconds'] = time.time() - start_time
        self.history['best_val_f1'] = best_f1
        return self.history
