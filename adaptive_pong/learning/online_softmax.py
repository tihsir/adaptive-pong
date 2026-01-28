"""Online softmax classifier with SGD."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

from .features import FEATURE_DIM
from ..game.constants import NUM_BINS, LEARNING_RATE, WEIGHT_DECAY


@dataclass
class OnlineSoftmaxModel:
    """Online multinomial logistic regression trained with SGD."""
    num_classes: int = NUM_BINS
    feature_dim: int = FEATURE_DIM
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    
    W: np.ndarray = field(default=None)
    b: np.ndarray = field(default=None)
    num_samples: int = 0
    cumulative_loss: float = 0.0
    
    def __post_init__(self):
        if self.W is None:
            self.W = np.zeros((self.num_classes, self.feature_dim), dtype=np.float32)
        if self.b is None:
            self.b = np.zeros(self.num_classes, dtype=np.float32)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        logits = self.W @ x + self.b if x.ndim == 1 else x @ self.W.T + self.b
        logits_max = np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    
    def predict(self, x: np.ndarray) -> int:
        return int(np.argmax(self.forward(x)))
    
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)
    
    def get_confidence(self, x: np.ndarray) -> float:
        return float(np.max(self.forward(x)))
    
    def compute_loss(self, x: np.ndarray, y: int) -> float:
        probs = self.forward(x)
        return -np.log(np.clip(probs[y], 1e-10, 1.0))
    
    def update(self, x: np.ndarray, y: int) -> float:
        probs = self.forward(x)
        loss = -np.log(np.clip(probs[y], 1e-10, 1.0))
        
        grad = probs.copy()
        grad[y] -= 1.0
        
        self.W -= self.learning_rate * (np.outer(grad, x) + self.weight_decay * self.W)
        self.b -= self.learning_rate * grad
        
        self.num_samples += 1
        self.cumulative_loss += loss
        return float(loss)
    
    def update_batch(self, X: np.ndarray, y: np.ndarray) -> float:
        return sum(self.update(X[i], y[i]) for i in range(len(X))) / len(X)
    
    def get_average_loss(self) -> float:
        return self.cumulative_loss / self.num_samples if self.num_samples else 0.0
    
    def get_params(self):
        return self.W.copy(), self.b.copy()
    
    def set_params(self, W, b):
        self.W, self.b = W.copy(), b.copy()
    
    def reset_stats(self):
        self.num_samples = 0
        self.cumulative_loss = 0.0
    
    def reset(self):
        self.W = np.zeros((self.num_classes, self.feature_dim), dtype=np.float32)
        self.b = np.zeros(self.num_classes, dtype=np.float32)
        self.reset_stats()
