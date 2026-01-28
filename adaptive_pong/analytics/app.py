"""Optional FastAPI dashboard."""
from __future__ import annotations

try:
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

from .history import get_all_sessions, get_aggregate_stats, get_session_events


def create_app():
    if not HAS_FASTAPI:
        raise ImportError("Install fastapi: pip install fastapi uvicorn")
    
    app = FastAPI(title="Adaptive Pong Analytics")
    
    @app.get("/", response_class=HTMLResponse)
    async def home():
        stats = get_aggregate_stats()
        sessions = get_all_sessions()
        
        rows = "".join(f"""
            <tr>
                <td>{s.timestamp[:16]}</td>
                <td class="{'win' if s.result == 'WIN' else 'loss'}">{s.result}</td>
                <td>{s.score_str}</td>
                <td>{s.total_player_hits}</td>
                <td>{f"{s.model_confidence:.1%}" if s.model_confidence else "N/A"}</td>
            </tr>
        """ for s in sessions[:20])
        
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Adaptive Pong</title>
            <style>
                body {{ font-family: system-ui; background: #0f0f19; color: #c8c8dc; max-width: 900px; margin: 0 auto; padding: 20px; }}
                h1 {{ color: #64b4ff; }}
                .stats {{ display: flex; gap: 20px; margin: 20px 0; }}
                .stat {{ background: #1a1a2e; padding: 15px 25px; border-radius: 8px; text-align: center; }}
                .stat-val {{ font-size: 2em; color: #64b4ff; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #333; }}
                th {{ color: #64b4ff; }}
                .win {{ color: #64b4ff; }} .loss {{ color: #ff6464; }}
            </style>
        </head>
        <body>
            <h1>Adaptive Pong</h1>
            <div class="stats">
                <div class="stat"><div class="stat-val">{stats['total_matches']}</div>Matches</div>
                <div class="stat"><div class="stat-val">{stats['wins']}-{stats['losses']}</div>Record</div>
                <div class="stat"><div class="stat-val">{stats['win_rate']:.0%}</div>Win Rate</div>
                <div class="stat"><div class="stat-val">{stats['total_training_samples']}</div>Samples</div>
            </div>
            <table>
                <tr><th>Date</th><th>Result</th><th>Score</th><th>Shots</th><th>AI Conf</th></tr>
                {rows}
            </table>
        </body>
        </html>
        """
    
    @app.get("/api/stats")
    async def api_stats():
        return get_aggregate_stats()
    
    @app.get("/api/sessions")
    async def api_sessions():
        return [{"session_id": s.session_id, "timestamp": s.timestamp, "result": s.result,
                 "player_score": s.player_score, "ai_score": s.ai_score,
                 "total_player_hits": s.total_player_hits, "model_confidence": s.model_confidence}
                for s in get_all_sessions()]
    
    @app.get("/api/sessions/{session_id}/events")
    async def api_events(session_id: str):
        return get_session_events(session_id)
    
    return app


def run_dashboard(host="127.0.0.1", port=8000):
    if not HAS_FASTAPI:
        print("Install: pip install fastapi uvicorn")
        return
    import uvicorn
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    run_dashboard()
