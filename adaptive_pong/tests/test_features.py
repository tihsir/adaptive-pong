"""Tests for features."""
import numpy as np
import pytest
from ..learning.features import (
    extract_features, compute_target_bin, y_to_bin, bin_to_y,
    simulate_y_with_bounces, HitEvent, FEATURE_DIM,
)
from ..game.constants import SCREEN_HEIGHT, NUM_BINS


class TestFeatures:
    def test_shape(self):
        f = extract_features(300, -150, 0.5, 200, 350, 2)
        assert f.shape == (FEATURE_DIM,) and f.dtype == np.float32
    
    def test_normalization(self):
        f = extract_features(300, -150, 0.5, 200, 350, 2)
        assert np.all(f >= -2) and np.all(f <= 2)
    
    def test_hit_offset_preserved(self):
        for off in [-1.0, 0.0, 1.0]:
            f = extract_features(0, 0, off, 0, 300, 0)
            assert f[2] == off
    
    def test_y_to_bin_boundaries(self):
        assert y_to_bin(0) == 0
        assert y_to_bin(SCREEN_HEIGHT) == NUM_BINS - 1
        assert y_to_bin(SCREEN_HEIGHT / 2) == NUM_BINS // 2
    
    def test_y_to_bin_clamp(self):
        assert y_to_bin(-100) == 0
        assert y_to_bin(SCREEN_HEIGHT + 100) == NUM_BINS - 1
    
    def test_bin_to_y_inverse(self):
        for b in range(NUM_BINS):
            y = bin_to_y(b)
            assert 0 <= y <= SCREEN_HEIGHT
            assert y_to_bin(y) == b
    
    def test_simulate_no_bounce(self):
        y = simulate_y_with_bounces(SCREEN_HEIGHT / 2, 100, 1.0)
        assert abs(y - (SCREEN_HEIGHT / 2 + 100)) < 1
    
    def test_simulate_bounce_top(self):
        y = simulate_y_with_bounces(50, -200, 0.5)
        assert 0 < y < SCREEN_HEIGHT
    
    def test_simulate_bounce_bottom(self):
        y = simulate_y_with_bounces(SCREEN_HEIGHT - 50, 200, 0.5)
        assert 0 < y < SCREEN_HEIGHT
    
    def test_compute_target_bin_straight(self):
        target_y, bin_idx = compute_target_bin(SCREEN_HEIGHT / 2, 0, 300, 700, 100)
        assert abs(target_y - SCREEN_HEIGHT / 2) < 1
        assert bin_idx == NUM_BINS // 2
    
    def test_compute_target_bin_angled(self):
        target_y, _ = compute_target_bin(SCREEN_HEIGHT / 2, 100, 300, 700, 100)
        assert target_y > SCREEN_HEIGHT / 2
    
    def test_hit_event_to_features(self):
        e = HitEvent(100, 300, 300, -100, 316, 300, 50, 0.2, 5, 3, 400, 6)
        f = e.to_features()
        assert f.shape == (FEATURE_DIM,) and not np.any(np.isnan(f))


class TestBinConversion:
    def test_all_bins_reachable(self):
        bins = {y_to_bin(y) for y in np.linspace(0, SCREEN_HEIGHT, 1000)}
        assert bins == set(range(NUM_BINS))
    
    def test_uniform_spacing(self):
        centers = [bin_to_y(i) for i in range(NUM_BINS)]
        spacing = centers[1] - centers[0]
        for i in range(2, NUM_BINS):
            assert abs((centers[i] - centers[i-1]) - spacing) < 0.01
