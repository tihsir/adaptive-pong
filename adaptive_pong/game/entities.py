"""Ball and Paddle entities."""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Literal, Callable
import pygame

from .constants import (
    SCREEN_WIDTH, SCREEN_HEIGHT, BALL_RADIUS, BALL_START_SPEED, 
    BALL_MAX_SPEED, BALL_SPEED_INCREMENT, PADDLE_WIDTH, PADDLE_HEIGHT, 
    PADDLE_MARGIN, PADDLE_SPEED, COLOR_PADDLE, COLOR_BALL,
)


@dataclass
class Paddle:
    x: float
    y: float
    width: int = PADDLE_WIDTH
    height: int = PADDLE_HEIGHT
    speed: float = PADDLE_SPEED
    velocity: float = 0.0
    side: Literal["left", "right"] = "left"
    
    @property
    def top(self): return self.y - self.height / 2
    @property
    def bottom(self): return self.y + self.height / 2
    @property
    def left(self): return self.x - self.width / 2
    @property
    def right(self): return self.x + self.width / 2
    @property
    def center_y(self): return self.y
    
    @property
    def rect(self):
        return pygame.Rect(int(self.left), int(self.top), self.width, self.height)
    
    def move(self, direction: float, dt: float):
        self.velocity = direction * self.speed
        self.y += self.velocity * dt
        self._clamp()
    
    def move_to(self, target_y: float, max_speed: float, dt: float):
        diff = target_y - self.y
        max_move = max_speed * dt
        if abs(diff) <= max_move:
            self.velocity = diff / dt if dt > 0 else 0
            self.y = target_y
        else:
            direction = 1 if diff > 0 else -1
            self.velocity = direction * max_speed
            self.y += direction * max_move
        self._clamp()
    
    def _clamp(self):
        half = self.height / 2
        self.y = max(half, min(SCREEN_HEIGHT - half, self.y))
    
    def draw(self, surface: pygame.Surface):
        pygame.draw.rect(surface, COLOR_PADDLE, self.rect, border_radius=4)


@dataclass
class Ball:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: int = BALL_RADIUS
    speed: float = BALL_START_SPEED
    on_paddle_hit: Callable[["Ball", Paddle, float], None] | None = field(default=None, repr=False)
    on_wall_hit: Callable[["Ball", str], None] | None = field(default=None, repr=False)
    on_goal: Callable[["Ball", str], None] | None = field(default=None, repr=False)
    
    @property
    def rect(self):
        return pygame.Rect(int(self.x - self.radius), int(self.y - self.radius), 
                          self.radius * 2, self.radius * 2)
    
    def reset(self, direction: Literal["left", "right"] | None = None):
        self.x = SCREEN_WIDTH / 2
        self.y = SCREEN_HEIGHT / 2
        self.speed = BALL_START_SPEED
        angle = random.uniform(-math.pi / 4, math.pi / 4)
        dir_x = random.choice([-1, 1]) if direction is None else (-1 if direction == "left" else 1)
        self.vx = dir_x * self.speed * math.cos(angle)
        self.vy = self.speed * math.sin(angle)
    
    def update(self, dt: float, paddles: list[Paddle]) -> str | None:
        prev_x = self.x
        self.x += self.vx * dt
        self.y += self.vy * dt
        
        # wall bounces
        if self.y - self.radius <= 0:
            self.y = self.radius
            self.vy = abs(self.vy)
            if self.on_wall_hit: self.on_wall_hit(self, "top")
        elif self.y + self.radius >= SCREEN_HEIGHT:
            self.y = SCREEN_HEIGHT - self.radius
            self.vy = -abs(self.vy)
            if self.on_wall_hit: self.on_wall_hit(self, "bottom")
        
        # paddle collisions
        for paddle in paddles:
            if self._check_paddle_collision(paddle, prev_x):
                self._handle_paddle_collision(paddle)
        
        # goals
        if self.x - self.radius <= 0:
            if self.on_goal: self.on_goal(self, "left")
            return "left"
        elif self.x + self.radius >= SCREEN_WIDTH:
            if self.on_goal: self.on_goal(self, "right")
            return "right"
        return None
    
    def _check_paddle_collision(self, paddle: Paddle, prev_x: float) -> bool:
        if self.y + self.radius < paddle.top or self.y - self.radius > paddle.bottom:
            return False
        if paddle.side == "left":
            if self.vx < 0 and self.x - self.radius <= paddle.right:
                return prev_x - self.radius >= paddle.right
        else:
            if self.vx > 0 and self.x + self.radius >= paddle.left:
                return prev_x + self.radius <= paddle.left
        return False
    
    def _handle_paddle_collision(self, paddle: Paddle):
        hit_offset = (self.y - paddle.y) / (paddle.height / 2)
        hit_offset = max(-1, min(1, hit_offset))
        angle = hit_offset * (math.pi / 3)  # max 60 degrees
        self.speed = min(self.speed + BALL_SPEED_INCREMENT, BALL_MAX_SPEED)
        
        direction = 1 if paddle.side == "left" else -1
        self.vx = direction * self.speed * math.cos(angle)
        self.vy = self.speed * math.sin(angle)
        
        if paddle.side == "left":
            self.x = paddle.right + self.radius
        else:
            self.x = paddle.left - self.radius
        
        if self.on_paddle_hit:
            self.on_paddle_hit(self, paddle, hit_offset)
    
    def draw(self, surface: pygame.Surface):
        pygame.draw.circle(surface, COLOR_BALL, (int(self.x), int(self.y)), self.radius)


def create_paddles() -> tuple[Paddle, Paddle]:
    player = Paddle(x=PADDLE_MARGIN + PADDLE_WIDTH / 2, y=SCREEN_HEIGHT / 2, side="left")
    ai = Paddle(x=SCREEN_WIDTH - PADDLE_MARGIN - PADDLE_WIDTH / 2, y=SCREEN_HEIGHT / 2, side="right")
    return player, ai


def create_ball() -> Ball:
    ball = Ball(x=SCREEN_WIDTH / 2, y=SCREEN_HEIGHT / 2)
    ball.reset()
    return ball
