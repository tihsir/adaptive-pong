"""UI components."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
import pygame

from .constants import (
    SCREEN_WIDTH, SCREEN_HEIGHT, CENTER_X, CENTER_Y,
    COLOR_TEXT, COLOR_ACCENT, COLOR_GRID, COLOR_BG, NUM_BINS,
)

if TYPE_CHECKING:
    from ..learning.metrics import MatchMetrics


@dataclass
class HUD:
    font: pygame.font.Font | None = None
    small_font: pygame.font.Font | None = None
    
    def init_fonts(self):
        pygame.font.init()
        self.font = pygame.font.Font(None, 48)
        self.small_font = pygame.font.Font(None, 24)
    
    def draw(self, surface, player_score, ai_score, fps=None, model_confidence=None):
        if not self.font:
            self.init_fonts()
        
        # center line
        for y in range(0, SCREEN_HEIGHT, 20):
            pygame.draw.rect(surface, COLOR_GRID, (CENTER_X - 2, y, 4, 10))
        
        # scores
        p_text = self.font.render(str(player_score), True, COLOR_TEXT)
        a_text = self.font.render(str(ai_score), True, COLOR_TEXT)
        surface.blit(p_text, (CENTER_X - 80, 30))
        surface.blit(a_text, (CENTER_X + 60, 30))
        
        if fps and self.small_font:
            surface.blit(self.small_font.render(f"FPS: {fps:.0f}", True, COLOR_GRID), (10, 10))
        
        if model_confidence is not None and self.small_font:
            conf_text = self.small_font.render(f"AI Confidence: {model_confidence:.1%}", True, COLOR_ACCENT)
            surface.blit(conf_text, (SCREEN_WIDTH - 160, 10))


class MenuScreen:
    def __init__(self):
        self.font = None
        self.title_font = None
        self.small_font = None
        self.selected = 0
        self.options = ["Play", "History", "Quit"]
    
    def init_fonts(self):
        pygame.font.init()
        self.title_font = pygame.font.Font(None, 72)
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)
    
    def handle_input(self, event) -> str | None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                self.selected = (self.selected - 1) % len(self.options)
            elif event.key == pygame.K_DOWN:
                self.selected = (self.selected + 1) % len(self.options)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return self.options[self.selected].lower()
        return None
    
    def draw(self, surface):
        if not self.font:
            self.init_fonts()
        
        surface.fill(COLOR_BG)
        
        title = self.title_font.render("ADAPTIVE PONG", True, COLOR_ACCENT)
        surface.blit(title, title.get_rect(center=(CENTER_X, 120)))
        
        subtitle = self.small_font.render("An AI that learns your playstyle", True, COLOR_TEXT)
        surface.blit(subtitle, subtitle.get_rect(center=(CENTER_X, 170)))
        
        for i, opt in enumerate(self.options):
            color = COLOR_ACCENT if i == self.selected else COLOR_TEXT
            text = self.font.render(opt, True, color)
            rect = text.get_rect(center=(CENTER_X, 280 + i * 50))
            if i == self.selected:
                pygame.draw.polygon(surface, COLOR_ACCENT, [
                    (rect.left - 30, rect.centery),
                    (rect.left - 15, rect.centery - 8),
                    (rect.left - 15, rect.centery + 8)
                ])
            surface.blit(text, rect)
        
        hint = self.small_font.render("W/S to move paddle | Arrow keys to navigate menu", True, COLOR_GRID)
        surface.blit(hint, hint.get_rect(center=(CENTER_X, SCREEN_HEIGHT - 40)))


class SummaryScreen:
    def __init__(self):
        self.font = None
        self.title_font = None
        self.small_font = None
    
    def init_fonts(self):
        pygame.font.init()
        self.title_font = pygame.font.Font(None, 48)
        self.font = pygame.font.Font(None, 28)
        self.small_font = pygame.font.Font(None, 22)
    
    def draw(self, surface, player_score, ai_score, metrics: "MatchMetrics | None" = None):
        if not self.font:
            self.init_fonts()
        
        surface.fill(COLOR_BG)
        
        winner = "YOU WIN!" if player_score > ai_score else "AI WINS!"
        color = COLOR_ACCENT if player_score > ai_score else COLOR_TEXT
        title = self.title_font.render(winner, True, color)
        surface.blit(title, title.get_rect(center=(CENTER_X, 60)))
        
        score = self.font.render(f"Final Score: {player_score} - {ai_score}", True, COLOR_TEXT)
        surface.blit(score, score.get_rect(center=(CENTER_X, 110)))
        
        if metrics:
            self._draw_metrics(surface, metrics)
        
        hint = self.small_font.render("Press SPACE to continue", True, COLOR_GRID)
        surface.blit(hint, hint.get_rect(center=(CENTER_X, SCREEN_HEIGHT - 30)))
    
    def _draw_metrics(self, surface, metrics):
        y = 150
        col1, col2 = 100, SCREEN_WIDTH // 2 + 50
        
        surface.blit(self.font.render("Your Playstyle", True, COLOR_ACCENT), (col1, y))
        y += 35
        
        if metrics.zone_distribution:
            self._draw_histogram(surface, metrics.zone_distribution, col1, y)
            y += 80
        
        for stat in [
            f"Shots: {metrics.total_player_hits}",
            f"Weak Side: {metrics.weak_side or 'N/A'}",
            f"Movement Entropy: {metrics.movement_entropy:.2f}" if metrics.movement_entropy else "Movement Entropy: N/A",
            f"Avg Reaction: {metrics.avg_reaction_time_ms:.0f}ms" if metrics.avg_reaction_time_ms else "Avg Reaction: N/A",
        ]:
            surface.blit(self.small_font.render(stat, True, COLOR_TEXT), (col1, y))
            y += 25
        
        # AI column
        y = 150
        surface.blit(self.font.render("AI Adaptation", True, COLOR_ACCENT), (col2, y))
        y += 35
        
        for stat in [
            f"Model Confidence: {metrics.model_confidence:.1%}" if metrics.model_confidence else "Model Confidence: N/A",
            f"Anticipation Level: {metrics.anticipation_offset:.1f}" if metrics.anticipation_offset else "Anticipation: N/A",
            f"Noise Level: {metrics.noise_level:.2f}" if metrics.noise_level else "Noise Level: N/A",
            f"Training Samples: {metrics.training_samples}",
            f"Predictions Made: {metrics.predictions_made}",
        ]:
            surface.blit(self.small_font.render(stat, True, COLOR_TEXT), (col2, y))
            y += 25
        
        if metrics.top_predicted_zones:
            y += 15
            surface.blit(self.small_font.render("AI's Zone Predictions:", True, COLOR_ACCENT), (col2, y))
            y += 25
            for zone, prob in metrics.top_predicted_zones[:3]:
                surface.blit(self.small_font.render(f"  Zone {zone}: {prob:.1%}", True, COLOR_TEXT), (col2, y))
                y += 22
    
    def _draw_histogram(self, surface, dist, x, y):
        bar_h, max_w = 12, 150
        max_val = max(dist) if dist else 1
        for i, val in enumerate(dist):
            bar_y = y + i * 14
            pygame.draw.rect(surface, COLOR_GRID, (x, bar_y, max_w, bar_h))
            if max_val > 0:
                w = int((val / max_val) * max_w)
                if w > 0:
                    pygame.draw.rect(surface, COLOR_ACCENT, (x, bar_y, w, bar_h))
            surface.blit(self.small_font.render(f"Z{i}", True, COLOR_TEXT), (x - 25, bar_y - 2))


class HistoryScreen:
    def __init__(self):
        self.font = None
        self.title_font = None
        self.small_font = None
        self.sessions = []
        self.scroll = 0
    
    def init_fonts(self):
        pygame.font.init()
        self.title_font = pygame.font.Font(None, 48)
        self.font = pygame.font.Font(None, 28)
        self.small_font = pygame.font.Font(None, 22)
    
    def load_sessions(self, sessions):
        self.sessions = sessions
        self.scroll = 0
    
    def handle_input(self, event) -> bool:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
            elif event.key == pygame.K_UP:
                self.scroll = max(0, self.scroll - 1)
            elif event.key == pygame.K_DOWN:
                self.scroll = min(max(0, len(self.sessions) - 8), self.scroll + 1)
        return False
    
    def draw(self, surface):
        if not self.font:
            self.init_fonts()
        
        surface.fill(COLOR_BG)
        title = self.title_font.render("Match History", True, COLOR_ACCENT)
        surface.blit(title, title.get_rect(center=(CENTER_X, 50)))
        
        if not self.sessions:
            no_data = self.font.render("No matches played yet!", True, COLOR_TEXT)
            surface.blit(no_data, no_data.get_rect(center=(CENTER_X, CENTER_Y)))
        else:
            headers = ["Date", "Result", "Score", "Your Shots", "AI Confidence"]
            hx = [50, 180, 320, 440, 580]
            y = 100
            for i, h in enumerate(headers):
                surface.blit(self.small_font.render(h, True, COLOR_ACCENT), (hx[i], y))
            pygame.draw.line(surface, COLOR_GRID, (40, y + 25), (SCREEN_WIDTH - 40, y + 25))
            
            y = 135
            for s in self.sessions[self.scroll:self.scroll + 8]:
                surface.blit(self.small_font.render(s.get("timestamp", "?")[:16], True, COLOR_TEXT), (hx[0], y))
                ps, ai_s = s.get("player_score", 0), s.get("ai_score", 0)
                result = "WIN" if ps > ai_s else "LOSS"
                color = COLOR_ACCENT if result == "WIN" else (200, 100, 100)
                surface.blit(self.small_font.render(result, True, color), (hx[1], y))
                surface.blit(self.small_font.render(f"{ps} - {ai_s}", True, COLOR_TEXT), (hx[2], y))
                surface.blit(self.small_font.render(str(s.get("total_player_hits", 0)), True, COLOR_TEXT), (hx[3], y))
                conf = s.get("model_confidence", 0)
                surface.blit(self.small_font.render(f"{conf:.1%}" if conf else "N/A", True, COLOR_TEXT), (hx[4], y))
                y += 30
            
            if self.scroll > 0:
                surface.blit(self.small_font.render("▲ More", True, COLOR_GRID), (CENTER_X - 30, 90))
            if self.scroll + 8 < len(self.sessions):
                surface.blit(self.small_font.render("▼ More", True, COLOR_GRID), (CENTER_X - 30, SCREEN_HEIGHT - 60))
        
        hint = self.small_font.render("ESC to return | UP/DOWN to scroll", True, COLOR_GRID)
        surface.blit(hint, hint.get_rect(center=(CENTER_X, SCREEN_HEIGHT - 30)))
