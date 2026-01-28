"""Feature extraction for player model."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..game.constants import (
    SCREEN_HEIGHT, SCREEN_WIDTH, PADDLE_HEIGHT,
    BALL_MAX_SPEED, PADDLE_SPEED, NUM_BINS, WINNING_SCORE,
)

if TYPE_CHECKING:
    from ..game.entities import Ball, Paddle

FEATURE_DIM = 6


@dataclass
class HitEvent:
    """Data from a player paddle hit."""
    ball_x: float
    ball_y: float
    ball_vx: float
    ball_vy: float
    ball_speed: float
    paddle_y: float
    paddle_velocity: float
    hit_offset: float
    player_score: int
    ai_score: int
    target_y: float | None = None
    target_bin: int | None = None
    
    def to_features(self) -> np.ndarray:
        return extract_features(
            self.ball_vx, self.ball_vy, self.hit_offset,
            self.paddle_velocity, self.ball_speed,
            self.player_score - self.ai_score
        )


def extract_features(ball_vx, ball_vy, hit_offset, paddle_velocity, ball_speed, score_diff) -> np.ndarray:
    return np.array([
        ball_vx / BALL_MAX_SPEED,
        ball_vy / BALL_MAX_SPEED,
        hit_offset,
        paddle_velocity / PADDLE_SPEED,
        ball_speed / BALL_MAX_SPEED,
        score_diff / WINNING_SCORE,
    ], dtype=np.float32)


def compute_target_bin(ball_y, ball_vy, ball_vx, target_x, ball_x):
    """Compute which bin ball will cross at target_x."""
    if abs(ball_vx) < 1:
        target_y = ball_y
    else:
        t = (target_x - ball_x) / ball_vx
        if t < 0:
            target_y = ball_y
        else:
            target_y = simulate_y_with_bounces(ball_y, ball_vy, t)
    return target_y, y_to_bin(target_y)


def simulate_y_with_bounces(start_y, vy, time):
    """Simulate y position with wall bounces."""
    y, remaining, current_vy = start_y, time, vy
    
    for _ in range(10):
        if remaining <= 0:
            break
        new_y = y + current_vy * remaining
        if new_y < 0:
            t_wall = -y / current_vy if current_vy != 0 else remaining
            remaining -= t_wall
            y, current_vy = 0, -current_vy
        elif new_y > SCREEN_HEIGHT:
            t_wall = (SCREEN_HEIGHT - y) / current_vy if current_vy != 0 else remaining
            remaining -= t_wall
            y, current_vy = SCREEN_HEIGHT, -current_vy
        else:
            y = new_y
            break
    
    return max(0, min(SCREEN_HEIGHT, y))


def y_to_bin(y, num_bins=NUM_BINS):
    normalized = y / SCREEN_HEIGHT
    return max(0, min(num_bins - 1, int(normalized * num_bins)))


def bin_to_y(bin_idx, num_bins=NUM_BINS):
    return (bin_idx + 0.5) * (SCREEN_HEIGHT / num_bins)


def create_hit_event(ball: "Ball", paddle: "Paddle", hit_offset, player_score, ai_score, ai_paddle_x):
    target_y, target_bin = compute_target_bin(ball.y, ball.vy, ball.vx, ai_paddle_x, ball.x)
    return HitEvent(
        ball.x, ball.y, ball.vx, ball.vy, ball.speed,
        paddle.y, paddle.velocity, hit_offset,
        player_score, ai_score, target_y, target_bin
    )
