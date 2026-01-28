"""Game engine."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from enum import Enum, auto
import pygame

from .constants import (
    SCREEN_WIDTH, SCREEN_HEIGHT, FPS, TITLE, FIXED_DT,
    COLOR_BG, WINNING_SCORE, DATA_DIR,
)
from .entities import Ball, Paddle, create_paddles, create_ball
from .ui import HUD, MenuScreen, SummaryScreen, HistoryScreen

from ..ai.adaptive import AdaptiveAI
from ..learning.features import create_hit_event
from ..learning.online_softmax import OnlineSoftmaxModel
from ..learning.memory import save_model, load_model, save_session, load_sessions
from ..learning.metrics import MetricsCollector, MatchMetrics


class GameState(Enum):
    MENU = auto()
    PLAYING = auto()
    PAUSED = auto()
    SUMMARY = auto()
    HISTORY = auto()


@dataclass
class GameEngine:
    screen: pygame.Surface | None = None
    clock: pygame.time.Clock | None = None
    state: GameState = GameState.MENU
    running: bool = True
    
    player_paddle: Paddle | None = None
    ai_paddle: Paddle | None = None
    ball: Ball | None = None
    player_score: int = 0
    ai_score: int = 0
    
    ai: AdaptiveAI | None = None
    model: OnlineSoftmaxModel = field(default_factory=OnlineSoftmaxModel)
    metrics_collector: MetricsCollector = field(default_factory=MetricsCollector)
    match_metrics: MatchMetrics | None = None
    match_start_time: float = 0.0
    
    hud: HUD = field(default_factory=HUD)
    menu: MenuScreen = field(default_factory=MenuScreen)
    summary: SummaryScreen = field(default_factory=SummaryScreen)
    history: HistoryScreen = field(default_factory=HistoryScreen)
    
    _last_ball_x: float = 0.0
    _player_moving: bool = False
    _last_move_recorded: bool = False
    
    def init(self):
        pygame.init()
        pygame.display.set_caption(TITLE)
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        
        self.hud.init_fonts()
        self.menu.init_fonts()
        self.summary.init_fonts()
        self.history.init_fonts()
        
        load_model(self.model)
        self.ai = AdaptiveAI(model=self.model)
        self.ai.metrics_collector = self.metrics_collector
    
    def run(self):
        accumulator = 0.0
        last_time = time.time()
        
        while self.running:
            now = time.time()
            frame_time = min(now - last_time, 0.1)
            last_time = now
            
            self._handle_events()
            
            if self.state == GameState.PLAYING:
                accumulator += frame_time
                while accumulator >= FIXED_DT:
                    self._update(FIXED_DT)
                    accumulator -= FIXED_DT
            
            self._render()
            self.clock.tick(FPS)
        
        pygame.quit()
    
    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            
            if self.state == GameState.MENU:
                result = self.menu.handle_input(event)
                if result == "play":
                    self._start_match()
                elif result == "history":
                    self.history.load_sessions(load_sessions())
                    self.state = GameState.HISTORY
                elif result == "quit":
                    self.running = False
            
            elif self.state == GameState.PLAYING:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.state = GameState.PAUSED
            
            elif self.state == GameState.PAUSED:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.state = GameState.PLAYING
                    elif event.key == pygame.K_q:
                        self._end_match()
            
            elif self.state == GameState.SUMMARY:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    self.state = GameState.MENU
            
            elif self.state == GameState.HISTORY:
                if self.history.handle_input(event):
                    self.state = GameState.MENU
    
    def _update(self, dt):
        if not self.ball or not self.player_paddle or not self.ai_paddle:
            return
        
        keys = pygame.key.get_pressed()
        direction = -1 if keys[pygame.K_w] or keys[pygame.K_UP] else (1 if keys[pygame.K_s] or keys[pygame.K_DOWN] else 0)
        
        now = time.time()
        if direction != 0:
            if not self._player_moving:
                self._player_moving = True
                if not self._last_move_recorded:
                    self.metrics_collector.record_player_first_move(now)
                    self._last_move_recorded = True
        else:
            self._player_moving = False
        
        self.player_paddle.move(direction, dt)
        self.metrics_collector.record_player_position(self.player_paddle.y, now)
        
        if self._last_ball_x >= SCREEN_WIDTH / 2 and self.ball.x < SCREEN_WIDTH / 2:
            self.metrics_collector.record_ball_cross_midline(now)
            self._last_move_recorded = False
        self._last_ball_x = self.ball.x
        
        self.ai.update(self.ball, self.ai_paddle, dt)
        
        goal = self.ball.update(dt, [self.player_paddle, self.ai_paddle])
        if goal:
            self._handle_goal(goal)
    
    def _handle_goal(self, side):
        if side == "left":
            self.ai_score += 1
            self.metrics_collector.record_player_miss(self.ball.y)
        else:
            self.player_score += 1
        
        self.metrics_collector.record_rally_end()
        
        if self.player_score >= WINNING_SCORE or self.ai_score >= WINNING_SCORE:
            self._end_match()
        else:
            self.ball.reset("left" if side == "left" else "right")
    
    def _handle_paddle_hit(self, ball, paddle, hit_offset):
        if paddle.side == "left":
            event = create_hit_event(ball, paddle, hit_offset, 
                                    self.player_score, self.ai_score, self.ai_paddle.x)
            self.metrics_collector.record_player_hit(event)
            if event.target_bin is not None:
                self.model.update(event.to_features(), event.target_bin)
        else:
            self.metrics_collector.record_ai_hit(ball.y, paddle.y)
    
    def _start_match(self):
        self.player_paddle, self.ai_paddle = create_paddles()
        self.ball = create_ball()
        self.ball.on_paddle_hit = self._handle_paddle_hit
        
        self.player_score = self.ai_score = 0
        self.metrics_collector.reset()
        self.match_start_time = time.time()
        
        self.ai.reset()
        self.ai.metrics_collector = self.metrics_collector
        
        self._last_ball_x = self.ball.x
        self._player_moving = False
        self._last_move_recorded = False
        self.state = GameState.PLAYING
    
    def _end_match(self):
        duration = time.time() - self.match_start_time
        self.match_metrics = self.metrics_collector.compute_metrics(self.model.num_samples)
        save_model(self.model)
        save_session(self.match_metrics, self.player_score, self.ai_score, duration)
        self.state = GameState.SUMMARY
    
    def _render(self):
        if not self.screen:
            return
        
        if self.state == GameState.MENU:
            self.menu.draw(self.screen)
        elif self.state == GameState.PLAYING:
            self._render_game()
        elif self.state == GameState.PAUSED:
            self._render_game()
            self._render_pause()
        elif self.state == GameState.SUMMARY:
            self.summary.draw(self.screen, self.player_score, self.ai_score, self.match_metrics)
        elif self.state == GameState.HISTORY:
            self.history.draw(self.screen)
        
        pygame.display.flip()
    
    def _render_game(self):
        self.screen.fill(COLOR_BG)
        if self.player_paddle: self.player_paddle.draw(self.screen)
        if self.ai_paddle: self.ai_paddle.draw(self.screen)
        if self.ball: self.ball.draw(self.screen)
        
        fps = self.clock.get_fps() if self.clock else 60
        conf = self.ai._anticipation_confidence if self.model.num_samples > 10 else None
        self.hud.draw(self.screen, self.player_score, self.ai_score, fps, conf)
    
    def _render_pause(self):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        overlay.fill((0, 0, 0))
        overlay.set_alpha(150)
        self.screen.blit(overlay, (0, 0))
        
        font = pygame.font.Font(None, 48)
        small = pygame.font.Font(None, 28)
        
        text = font.render("PAUSED", True, (255, 255, 255))
        self.screen.blit(text, text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 30)))
        
        for i, msg in enumerate(["Press ESC to resume", "Press Q to quit match"]):
            t = small.render(msg, True, (200, 200, 200))
            self.screen.blit(t, t.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20 + i * 30)))


def main():
    print(f"Adaptive Pong - Data at: {DATA_DIR}")
    print("Controls: W/S to move, ESC to pause")
    print()
    engine = GameEngine()
    engine.init()
    engine.run()
