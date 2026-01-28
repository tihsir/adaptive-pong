# Adaptive Pong

A Pong game where the AI learns your playstyle and adapts — without cheating.

## Quick Start

```bash
pip install pygame numpy
python -m adaptive_pong
```

## How It Works

The AI uses online logistic regression to predict where you'll hit the ball. Every time you return, it:

1. Records your paddle position, ball angle, velocity
2. Computes which zone the ball will cross on its side
3. Updates the model with SGD
4. Next rally, pre-positions toward your predicted zone

The AI still has human-like constraints: reaction delay (180ms), max speed, tracking noise. As confidence grows, it anticipates better and noise decreases — but it can still be beaten.

## Controls

- **W/S** or **↑/↓**: Move paddle
- **ESC**: Pause
- **Space/Enter**: Select menu options

## Data

Everything saves to `~/.adaptive_pong/`:
- `model.npz` - trained weights
- `sessions/` - match summaries
- `events/` - detailed logs

The AI remembers you across sessions.

## Post-Match Analytics

After each match, you'll see:
- Your preferred target zones (histogram)
- Weak side (top/bottom)
- Movement entropy
- AI confidence and adaptation metrics

## Running Tests

```bash
pip install pytest
pytest -v
```

## Optional Dashboard

```bash
pip install fastapi uvicorn
python -m adaptive_pong.analytics.app
# http://127.0.0.1:8000
```

## Project Structure

```
adaptive_pong/
├── game/         # engine, entities, UI
├── ai/           # baseline + adaptive policies
├── learning/     # softmax model, features, persistence
├── analytics/    # history viewer, optional API
└── tests/
```

## License

MIT
