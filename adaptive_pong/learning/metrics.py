"""Match analytics."""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict
from typing import TYPE_CHECKING
import numpy as np

from ..game.constants import NUM_BINS, SCREEN_HEIGHT, CENTER_Y

if TYPE_CHECKING:
    from .features import HitEvent


@dataclass
class MatchMetrics:
    total_player_hits: int = 0
    total_ai_hits: int = 0
    total_rallies: int = 0
    zone_distribution: list = field(default_factory=list)
    weak_side: str | None = None
    movement_entropy: float | None = None
    avg_reaction_time_ms: float | None = None
    model_confidence: float | None = None
    anticipation_offset: float | None = None
    noise_level: float | None = None
    training_samples: int = 0
    predictions_made: int = 0
    top_predicted_zones: list = field(default_factory=list)


class MetricsCollector:
    def __init__(self, num_bins=NUM_BINS):
        self.num_bins = num_bins
        self.player_hits = []
        self.ai_hits = []
        self.zone_counts = defaultdict(int)
        self.player_positions = []
        self.player_position_times = []
        self.ball_cross_times = []
        self.player_move_times = []
        self.misses_top = 0
        self.misses_bottom = 0
        self.prediction_confidences = []
        self.anticipation_offsets = []
        self.noise_levels = []
        self.zone_predictions = defaultdict(float)
        self.rally_count = 0
    
    def record_player_hit(self, event: "HitEvent"):
        self.player_hits.append(event)
        if event.target_bin is not None:
            self.zone_counts[event.target_bin] += 1
    
    def record_ai_hit(self, ball_y, paddle_y):
        self.ai_hits.append({"ball_y": ball_y, "paddle_y": paddle_y})
    
    def record_player_position(self, y, time):
        self.player_positions.append(y)
        self.player_position_times.append(time)
    
    def record_ball_cross_midline(self, time):
        self.ball_cross_times.append(time)
    
    def record_player_first_move(self, time):
        self.player_move_times.append(time)
    
    def record_player_miss(self, ball_y):
        if ball_y < CENTER_Y:
            self.misses_top += 1
        else:
            self.misses_bottom += 1
    
    def record_prediction(self, confidence, predicted_zone, zone_probs):
        self.prediction_confidences.append(confidence)
        for i, p in enumerate(zone_probs):
            self.zone_predictions[i] += p
    
    def record_anticipation(self, offset):
        self.anticipation_offsets.append(offset)
    
    def record_noise_level(self, noise):
        self.noise_levels.append(noise)
    
    def record_rally_end(self):
        self.rally_count += 1
    
    def compute_metrics(self, training_samples=0) -> MatchMetrics:
        m = MatchMetrics()
        m.total_player_hits = len(self.player_hits)
        m.total_ai_hits = len(self.ai_hits)
        m.total_rallies = self.rally_count
        m.zone_distribution = self._zone_dist()
        m.weak_side = self._weak_side()
        m.movement_entropy = self._entropy()
        m.avg_reaction_time_ms = self._reaction_time()
        
        if self.prediction_confidences:
            m.model_confidence = np.mean(self.prediction_confidences)
        if self.anticipation_offsets:
            m.anticipation_offset = np.mean(self.anticipation_offsets)
        if self.noise_levels:
            m.noise_level = np.mean(self.noise_levels)
        
        m.training_samples = training_samples
        m.predictions_made = len(self.prediction_confidences)
        m.top_predicted_zones = self._top_zones()
        return m
    
    def _zone_dist(self):
        total = sum(self.zone_counts.values())
        if total == 0:
            return [0.0] * self.num_bins
        return [self.zone_counts[i] / total for i in range(self.num_bins)]
    
    def _weak_side(self):
        if self.misses_top == 0 and self.misses_bottom == 0:
            return None
        if self.misses_top > self.misses_bottom * 1.5:
            return "top"
        if self.misses_bottom > self.misses_top * 1.5:
            return "bottom"
        return None
    
    def _entropy(self):
        if len(self.player_positions) < 10:
            return None
        pos = np.array(self.player_positions)
        acc = np.diff(np.diff(pos))
        if len(acc) == 0:
            return 0.0
        hist, _ = np.histogram(acc, bins=10)
        probs = hist / hist.sum()
        probs = probs[probs > 0]
        if len(probs) == 0:
            return 0.0
        entropy = -np.sum(probs * np.log2(probs))
        return float(entropy / np.log2(10))
    
    def _reaction_time(self):
        if not self.ball_cross_times or not self.player_move_times:
            return None
        times = []
        for cross in self.ball_cross_times:
            for move in self.player_move_times:
                if move > cross:
                    times.append(move - cross)
                    break
        return float(np.mean(times) * 1000) if times else None
    
    def _top_zones(self):
        if not self.zone_predictions:
            return []
        total = sum(self.zone_predictions.values())
        if total == 0:
            return []
        zones = [(z, p / total) for z, p in self.zone_predictions.items()]
        zones.sort(key=lambda x: x[1], reverse=True)
        return zones[:3]
    
    def reset(self):
        self.player_hits.clear()
        self.ai_hits.clear()
        self.zone_counts.clear()
        self.player_positions.clear()
        self.player_position_times.clear()
        self.ball_cross_times.clear()
        self.player_move_times.clear()
        self.misses_top = self.misses_bottom = 0
        self.prediction_confidences.clear()
        self.anticipation_offsets.clear()
        self.noise_levels.clear()
        self.zone_predictions.clear()
        self.rally_count = 0
