"""AI constraints - reaction delay, speed limits, noise."""
from __future__ import annotations
import random
import time
from dataclasses import dataclass, field
from collections import deque

from ..game.constants import (
    AI_REACTION_DELAY_MS, AI_MAX_SPEED, AI_TRACKING_NOISE,
    AI_BASE_ERROR, AI_SMOOTHING,
)


@dataclass
class AIConstraints:
    """Enforces human-like limitations on AI."""
    reaction_delay_ms: float = AI_REACTION_DELAY_MS
    max_speed: float = AI_MAX_SPEED
    tracking_noise: float = AI_TRACKING_NOISE
    base_error: float = AI_BASE_ERROR
    smoothing_factor: float = AI_SMOOTHING
    
    _target_history: deque = field(default_factory=lambda: deque(maxlen=100))
    _smoothed_target: float = 0.0
    _last_update: float = field(default_factory=time.time)
    
    def __post_init__(self):
        self._target_history = deque(maxlen=100)
        self._last_update = time.time()
    
    def get_delayed_target(self, current_target: float, current_time: float) -> float:
        self._target_history.append((current_time, current_target))
        target_time = current_time - self.reaction_delay_ms / 1000.0
        
        delayed = current_target
        for t, target in self._target_history:
            if t <= target_time:
                delayed = target
            else:
                break
        return delayed
    
    def apply_noise(self, target: float, confidence: float = 0.0) -> float:
        scale = self.base_error * (1 - confidence * 0.5)
        return target + random.gauss(0, scale * self.tracking_noise)
    
    def smooth_target(self, new_target: float) -> float:
        self._smoothed_target = (
            self.smoothing_factor * new_target +
            (1 - self.smoothing_factor) * self._smoothed_target
        )
        return self._smoothed_target
    
    def clamp_movement(self, current_y: float, target_y: float, dt: float) -> float:
        max_move = self.max_speed * dt
        diff = target_y - current_y
        if abs(diff) <= max_move:
            return target_y
        return current_y + (max_move if diff > 0 else -max_move)
    
    def reset(self):
        self._target_history.clear()
        self._smoothed_target = 0.0
        self._last_update = time.time()


@dataclass 
class AdaptiveConstraints(AIConstraints):
    """Constraints that adapt based on model confidence."""
    noise_reduction_factor: float = 0.5
    adaptation_level: float = 0.0
    
    def update_adaptation(self, model_confidence: float):
        self.adaptation_level = 0.9 * self.adaptation_level + 0.1 * model_confidence
    
    def get_effective_noise(self) -> float:
        return self.tracking_noise * (1 - self.adaptation_level * self.noise_reduction_factor)
    
    def apply_noise(self, target: float, confidence: float = 0.0) -> float:
        effective = self.get_effective_noise()
        scale = self.base_error * (1 - confidence * 0.5)
        return target + random.gauss(0, scale * effective)
