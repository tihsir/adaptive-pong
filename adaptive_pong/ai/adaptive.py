"""Adaptive AI - uses learned model to anticipate returns."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import numpy as np

from .baseline import BaselineAI
from .constraints import AdaptiveConstraints
from ..game.constants import (
    SCREEN_WIDTH, SCREEN_HEIGHT, CENTER_Y,
    MIN_CONFIDENCE, MAX_ANTICIPATION_OFFSET, NUM_BINS,
)
from ..learning.features import bin_to_y
from ..learning.online_softmax import OnlineSoftmaxModel

if TYPE_CHECKING:
    from ..game.entities import Ball, Paddle
    from ..learning.metrics import MetricsCollector


@dataclass
class AdaptiveAI(BaselineAI):
    """Learning-based AI that anticipates player returns."""
    model: OnlineSoftmaxModel = field(default_factory=OnlineSoftmaxModel)
    constraints: AdaptiveConstraints = field(default_factory=AdaptiveConstraints)
    metrics_collector: "MetricsCollector | None" = None
    
    _anticipation_target: float | None = None
    _anticipation_confidence: float = 0.0
    _last_pred_time: float = 0.0
    _pred_interval: float = 0.1
    
    def get_target(self, ball: "Ball", paddle: "Paddle", dt: float) -> float:
        now = time.time()
        
        if self.model.num_samples > 10:
            conf = self._anticipation_confidence if self._anticipation_confidence > 0 else 1.0 / NUM_BINS
            self.constraints.update_adaptation(conf)
        
        ball_to_player = ball.vx < 0
        ball_to_ai = ball.vx > 0
        
        if ball_to_player and ball.x < SCREEN_WIDTH * 0.7:
            target = self._get_anticipation(ball, paddle, now)
        elif ball_to_ai:
            target = self._estimate_intersection(ball, paddle)
            self._anticipation_target = None
        else:
            tracking = self._estimate_intersection(ball, paddle)
            if self._anticipation_target is not None:
                target = 0.5 * self._anticipation_target + 0.5 * tracking
            else:
                target = tracking
        
        delayed = self.constraints.get_delayed_target(target, now)
        smoothed = self.constraints.smooth_target(delayed)
        noisy = self.constraints.apply_noise(smoothed, self._anticipation_confidence)
        
        half = paddle.height / 2
        self._current_target = max(half, min(SCREEN_HEIGHT - half, noisy))
        
        if self.metrics_collector:
            self.metrics_collector.record_noise_level(self.constraints.get_effective_noise())
        
        return self._current_target
    
    def _get_anticipation(self, ball, paddle, now) -> float:
        if now - self._last_pred_time > self._pred_interval:
            self._update_prediction(ball, paddle)
            self._last_pred_time = now
        
        if self._anticipation_target is not None:
            offset = self._compute_offset()
            if self.metrics_collector:
                self.metrics_collector.record_anticipation(offset)
            center_weight = 1.0 - min(self._anticipation_confidence, 0.8)
            return center_weight * CENTER_Y + (1 - center_weight) * self._anticipation_target
        return CENTER_Y
    
    def _update_prediction(self, ball, paddle):
        if self.model.num_samples < 5:
            return
        
        features = np.array([
            ball.vx / 600, ball.vy / 600, 0.0, 0.0, ball.speed / 600, 0.0
        ], dtype=np.float32)
        
        probs = self.model.predict_proba(features)
        pred_bin = int(np.argmax(probs))
        confidence = float(np.max(probs))
        
        self._anticipation_target = bin_to_y(pred_bin)
        self._anticipation_confidence = confidence
        
        if self.metrics_collector:
            self.metrics_collector.record_prediction(confidence, pred_bin, probs)
    
    def _compute_offset(self) -> float:
        if self._anticipation_confidence < MIN_CONFIDENCE:
            return 0.0
        factor = (self._anticipation_confidence - MIN_CONFIDENCE) / (1.0 - MIN_CONFIDENCE)
        return factor * MAX_ANTICIPATION_OFFSET
    
    def update(self, ball: "Ball", paddle: "Paddle", dt: float):
        target = self.get_target(ball, paddle, dt)
        clamped = self.constraints.clamp_movement(paddle.y, target, dt)
        paddle.move_to(clamped, self.constraints.max_speed, dt)
    
    def reset(self):
        super().reset()
        self._anticipation_target = None
        self._anticipation_confidence = 0.0
        self._last_pred_time = 0.0
