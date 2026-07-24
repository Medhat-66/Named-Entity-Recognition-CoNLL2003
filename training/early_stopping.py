from typing import Optional

class EarlyStopping:

    def __init__(self, patience: int=3, mode: str='max', min_delta: float=0.0001) -> None:
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def step(self, current_score: float) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            return False
        improved = current_score > self.best_score + self.min_delta if self.mode == 'max' else current_score < self.best_score - self.min_delta
        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
