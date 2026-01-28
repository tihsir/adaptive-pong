"""Persistence for model and sessions."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np

from ..game.constants import DATA_DIR

if TYPE_CHECKING:
    from .online_softmax import OnlineSoftmaxModel
    from .metrics import MatchMetrics

MODEL_PATH = DATA_DIR / "model.npz"
SESSIONS_DIR = DATA_DIR / "sessions"
EVENTS_DIR = DATA_DIR / "events"


@dataclass
class SessionSummary:
    timestamp: str
    duration_seconds: float
    player_score: int
    ai_score: int
    total_player_hits: int
    total_ai_hits: int
    total_rallies: int
    zone_distribution: list
    weak_side: str | None
    movement_entropy: float | None
    avg_reaction_time_ms: float | None
    model_confidence: float | None
    anticipation_offset: float | None
    noise_level: float | None
    training_samples: int
    predictions_made: int
    top_predicted_zones: list


def save_model(model: "OnlineSoftmaxModel"):
    np.savez(MODEL_PATH, W=model.W, b=model.b, 
             num_samples=model.num_samples, cumulative_loss=model.cumulative_loss)


def load_model(model: "OnlineSoftmaxModel") -> bool:
    if not MODEL_PATH.exists():
        return False
    try:
        data = np.load(MODEL_PATH)
        model.W = data["W"]
        model.b = data["b"]
        model.num_samples = int(data["num_samples"])
        model.cumulative_loss = float(data["cumulative_loss"])
        return True
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        return False


def save_session(metrics: "MatchMetrics", player_score, ai_score, duration) -> str:
    timestamp = datetime.now().isoformat()
    session_id = timestamp.replace(":", "-").replace(".", "-")
    
    summary = SessionSummary(
        timestamp=timestamp, duration_seconds=duration,
        player_score=player_score, ai_score=ai_score,
        total_player_hits=metrics.total_player_hits,
        total_ai_hits=metrics.total_ai_hits,
        total_rallies=metrics.total_rallies,
        zone_distribution=metrics.zone_distribution,
        weak_side=metrics.weak_side,
        movement_entropy=metrics.movement_entropy,
        avg_reaction_time_ms=metrics.avg_reaction_time_ms,
        model_confidence=metrics.model_confidence,
        anticipation_offset=metrics.anticipation_offset,
        noise_level=metrics.noise_level,
        training_samples=metrics.training_samples,
        predictions_made=metrics.predictions_made,
        top_predicted_zones=metrics.top_predicted_zones,
    )
    
    with open(SESSIONS_DIR / f"{session_id}.json", "w") as f:
        json.dump(asdict(summary), f, indent=2)
    return session_id


def load_sessions() -> list:
    sessions = []
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            with open(path) as f:
                sessions.append(json.load(f))
        except Exception as e:
            print(f"Warning: Could not load {path}: {e}")
    sessions.sort(key=lambda s: s.get("timestamp", ""), reverse=True)
    return sessions


def save_events(events, session_id):
    with open(EVENTS_DIR / f"{session_id}.jsonl", "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


def load_events(session_id) -> list:
    path = EVENTS_DIR / f"{session_id}.jsonl"
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def get_total_training_samples() -> int:
    if not MODEL_PATH.exists():
        return 0
    try:
        return int(np.load(MODEL_PATH)["num_samples"])
    except:
        return 0


def delete_model() -> bool:
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()
        return True
    return False
