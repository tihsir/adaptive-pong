"""Baseline AI - simple tracking without learning."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .constraints import AIConstraints
from ..game.constants import SCREEN_HEIGHT, SCREEN_WIDTH, CENTER_Y

if TYPE_CHECKING:
    from ..game.entities import Ball, Paddle


@dataclass
class BaselineAI:
    """Non-learning AI that tracks ball with human-like constraints."""
    constraints: AIConstraints = field(default_factory=AIConstraints)
    _current_target: float = CENTER_Y
    _last_update: float = field(default_factory=time.time)
    
    def __post_init__(self):
        self._last_update = time.time()
    
    def get_target(self, ball: "Ball", paddle: "Paddle", dt: float) -> float:
        now = time.time()
        
        if ball.vx > 0 and ball.x > SCREEN_WIDTH * 0.2:
            target = self._estimate_intersection(ball, paddle)
        else:
            target = CENTER_Y + (ball.y - CENTER_Y) * 0.3
        
        delayed = self.constraints.get_delayed_target(target, now)
        smoothed = self.constraints.smooth_target(delayed)
        noisy = self.constraints.apply_noise(smoothed)
        
        half = paddle.height / 2
        self._current_target = max(half, min(SCREEN_HEIGHT - half, noisy))
        self._last_update = now
        return self._current_target
    
    def _estimate_intersection(self, ball: "Ball", paddle: "Paddle") -> float:
        if abs(ball.vx) < 1:
            return ball.y
        
        t = (paddle.x - ball.x) / ball.vx
        if t < 0:
            return ball.y
        
        y = ball.y + ball.vy * t
        return max(0, min(SCREEN_HEIGHT, y))
    
    def update(self, ball: "Ball", paddle: "Paddle", dt: float):
        target = self.get_target(ball, paddle, dt)
        clamped = self.constraints.clamp_movement(paddle.y, target, dt)
        paddle.move_to(clamped, self.constraints.max_speed, dt)
    
    def reset(self):
        self._current_target = CENTER_Y
        self.constraints.reset()
