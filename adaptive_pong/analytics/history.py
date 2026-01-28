"""Session history."""
from __future__ import annotations
from dataclasses import dataclass
from ..learning.memory import load_sessions, load_events
from ..game.constants import DATA_DIR


@dataclass
class SessionRecord:
    session_id: str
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
    
    @property
    def result(self): return "WIN" if self.player_score > self.ai_score else "LOSS"
    
    @property
    def score_str(self): return f"{self.player_score} - {self.ai_score}"
    
    @property
    def duration_str(self):
        m, s = int(self.duration_seconds // 60), int(self.duration_seconds % 60)
        return f"{m}:{s:02d}"
    
    @classmethod
    def from_dict(cls, d):
        return cls(
            session_id=d.get("timestamp", "").replace(":", "-").replace(".", "-"),
            timestamp=d.get("timestamp", ""),
            duration_seconds=d.get("duration_seconds", 0),
            player_score=d.get("player_score", 0),
            ai_score=d.get("ai_score", 0),
            total_player_hits=d.get("total_player_hits", 0),
            total_ai_hits=d.get("total_ai_hits", 0),
            total_rallies=d.get("total_rallies", 0),
            zone_distribution=d.get("zone_distribution", []),
            weak_side=d.get("weak_side"),
            movement_entropy=d.get("movement_entropy"),
            avg_reaction_time_ms=d.get("avg_reaction_time_ms"),
            model_confidence=d.get("model_confidence"),
            anticipation_offset=d.get("anticipation_offset"),
            noise_level=d.get("noise_level"),
            training_samples=d.get("training_samples", 0),
            predictions_made=d.get("predictions_made", 0),
            top_predicted_zones=d.get("top_predicted_zones", []),
        )


def get_all_sessions():
    return [SessionRecord.from_dict(s) for s in load_sessions()]


def get_session_events(session_id):
    return load_events(session_id)


def get_aggregate_stats():
    sessions = get_all_sessions()
    if not sessions:
        return {"total_matches": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "total_playtime_seconds": 0, "total_training_samples": 0, "avg_model_confidence": None}
    
    wins = sum(1 for s in sessions if s.result == "WIN")
    confs = [s.model_confidence for s in sessions[:10] if s.model_confidence]
    
    return {
        "total_matches": len(sessions),
        "wins": wins,
        "losses": len(sessions) - wins,
        "win_rate": wins / len(sessions),
        "total_playtime_seconds": sum(s.duration_seconds for s in sessions),
        "total_training_samples": sessions[0].training_samples if sessions else 0,
        "avg_model_confidence": sum(confs) / len(confs) if confs else None,
    }


def print_history():
    sessions = get_all_sessions()
    stats = get_aggregate_stats()
    print(f"\nMatches: {stats['total_matches']} | Record: {stats['wins']}W-{stats['losses']}L")
    for s in sessions[:10]:
        print(f"  {s.timestamp[:16]} | {s.result} {s.score_str}")
