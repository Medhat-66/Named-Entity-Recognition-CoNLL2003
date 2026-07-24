import time
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm
from evaluation.metrics import compute_seqeval_metrics
from training.early_stopping import EarlyStopping
from utils.config import CONFIG

def _decode_predictions(predictions: List[List[int]], labels: torch.Tensor, id2label: Dict[int, str]) -> (List[List[str]], List[List[str]]):
    true_labels, pred_labels = ([], [])
    for pred_seq, label_seq in zip(predictions, labels.tolist()):
        cur_true, cur_pred = ([], [])
        for p, l in zip(pred_seq, label_seq):
            if l == -100:
                continue
            cur_true.append(id2label[l])
            cur_pred.append(id2label[p])
        true_labels.append(cur_true)
        pred_labels.append(cur_pred)
    return (true_labels, pred_labels)

class RNNTrainer:

    def __init__(self, model: nn.Module, model_name: str, device: torch.device, use_crf: bool=False, learning_rate: float=CONFIG.learning_rate_rnn) -> None:
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.use_crf = use_crf
        self.id2label = CONFIG.id2label
        self.optimizer = Adam(self.model.parameters(), lr=learning_rate, weight_decay=CONFIG.weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', factor=0.5, patience=1)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        self.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        self.history = {'train_loss': [], 'val_loss': [], 'val_f1': []}

    def _forward_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch['input_ids'].to(self.device)
        char_ids = batch['char_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        labels = batch['labels'].to(self.device)
        if self.use_crf:
            loss = self.model(input_ids, char_ids, attention_mask, labels=labels)
        else:
            logits = self.model(input_ids, char_ids, attention_mask)
            loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
        return loss

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        progress = tqdm(dataloader, desc=f'[{self.model_name}] Training', leave=False)
        for batch in progress:
            self.optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                loss = self._forward_loss(batch)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), CONFIG.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())
        return total_loss / max(len(dataloader), 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict:
        self.model.eval()
        total_loss = 0.0
        all_true, all_pred = ([], [])
        for batch in tqdm(dataloader, desc=f'[{self.model_name}] Evaluating', leave=False):
            input_ids = batch['input_ids'].to(self.device)
            char_ids = batch['char_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            if self.use_crf:
                loss = self.model(input_ids, char_ids, attention_mask, labels=labels)
                predictions = self.model(input_ids, char_ids, attention_mask)
                seq_len = labels.size(1)
                predictions = [p + [0] * (seq_len - len(p)) for p in predictions]
            else:
                logits = self.model(input_ids, char_ids, attention_mask)
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                predictions = logits.argmax(dim=-1).tolist()
            total_loss += loss.item()
            true_labels, pred_labels = _decode_predictions(predictions, labels.cpu(), self.id2label)
            all_true.extend(true_labels)
            all_pred.extend(pred_labels)
        metrics = compute_seqeval_metrics(all_true, all_pred)
        metrics['loss'] = total_loss / max(len(dataloader), 1)
        return metrics

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, num_epochs: int=CONFIG.num_epochs, checkpoint_path: Optional[str]=None) -> Dict:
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
            self.scheduler.step(val_f1)
            print(f"Epoch {epoch}/{num_epochs} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | val_f1={val_f1:.4f}")
            if val_f1 > best_f1:
                best_f1 = val_f1
                if checkpoint_path:
                    torch.save(self.model.state_dict(), checkpoint_path)
            if early_stopper.step(val_f1):
                print(f'Early stopping triggered at epoch {epoch}.')
                break
        self.history['training_time_seconds'] = time.time() - start_time
        self.history['best_val_f1'] = best_f1
        return self.history
