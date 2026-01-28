"""Tests for persistence."""
import json
from unittest.mock import patch
import numpy as np
import pytest
from ..learning.online_softmax import OnlineSoftmaxModel
from ..learning.metrics import MatchMetrics
from ..learning import memory


class TestModelPersistence:
    def test_roundtrip(self, tmp_path):
        m = OnlineSoftmaxModel(num_classes=5, feature_dim=4)
        m.W = np.random.randn(5, 4).astype(np.float32)
        m.b = np.random.randn(5).astype(np.float32)
        m.num_samples = 42
        m.cumulative_loss = 12.5
        
        path = tmp_path / "model.npz"
        with patch.object(memory, "MODEL_PATH", path):
            memory.save_model(m)
            m2 = OnlineSoftmaxModel(num_classes=5, feature_dim=4)
            assert memory.load_model(m2)
        
        assert np.allclose(m.W, m2.W) and np.allclose(m.b, m2.b)
        assert m2.num_samples == 42
    
    def test_load_missing(self, tmp_path):
        with patch.object(memory, "MODEL_PATH", tmp_path / "nope.npz"):
            assert not memory.load_model(OnlineSoftmaxModel())
    
    def test_delete(self, tmp_path):
        path = tmp_path / "model.npz"
        np.savez(path, W=np.zeros((3, 2)), b=np.zeros(3))
        with patch.object(memory, "MODEL_PATH", path):
            assert memory.delete_model()
        assert not path.exists()


class TestSessionPersistence:
    def test_save(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir()
        
        m = MatchMetrics(total_player_hits=50, total_ai_hits=45, total_rallies=20,
                        zone_distribution=[0.1] * 9, training_samples=150)
        
        with patch.object(memory, "SESSIONS_DIR", sessions_dir):
            memory.save_session(m, 11, 7, 245.5)
        
        files = list(sessions_dir.glob("*.json"))
        assert len(files) == 1
        with open(files[0]) as f:
            data = json.load(f)
        assert data["player_score"] == 11
    
    def test_load_sorted(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir()
        
        for ts in ["2024-01-15T10:00:00", "2024-01-15T12:00:00", "2024-01-15T11:00:00"]:
            with open(sessions_dir / f"{ts.replace(':', '-')}.json", "w") as f:
                json.dump({"timestamp": ts, "player_score": 11, "ai_score": 5}, f)
        
        with patch.object(memory, "SESSIONS_DIR", sessions_dir):
            sessions = memory.load_sessions()
        
        assert [s["timestamp"] for s in sessions] == [
            "2024-01-15T12:00:00", "2024-01-15T11:00:00", "2024-01-15T10:00:00"
        ]


class TestEventPersistence:
    def test_roundtrip(self, tmp_path):
        events_dir = tmp_path / "events"
        events_dir.mkdir()
        
        events = [{"type": "hit", "time": 1.5}, {"type": "goal", "scorer": "player"}]
        
        with patch.object(memory, "EVENTS_DIR", events_dir):
            memory.save_events(events, "test-123")
            loaded = memory.load_events("test-123")
        
        assert len(loaded) == 2
        assert loaded[1]["scorer"] == "player"
    
    def test_load_missing(self, tmp_path):
        with patch.object(memory, "EVENTS_DIR", tmp_path / "events"):
            assert memory.load_events("nope") == []
