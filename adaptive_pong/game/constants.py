"""Config and constants."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"
DATA_DIR = Path.home() / ".adaptive_pong"

DATA_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "sessions").mkdir(exist_ok=True)
(DATA_DIR / "events").mkdir(exist_ok=True)

with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

# display
SCREEN_WIDTH = CONFIG["display"]["width"]
SCREEN_HEIGHT = CONFIG["display"]["height"]
FPS = CONFIG["display"]["fps"]
TITLE = CONFIG["display"]["title"]

# game
WINNING_SCORE = CONFIG["game"]["winning_score"]
BALL_START_SPEED = CONFIG["game"]["ball_start_speed"]
BALL_MAX_SPEED = CONFIG["game"]["ball_max_speed"]
BALL_SPEED_INCREMENT = CONFIG["game"]["ball_speed_increment"]
BALL_RADIUS = CONFIG["game"]["ball_radius"]
PADDLE_WIDTH = CONFIG["game"]["paddle_width"]
PADDLE_HEIGHT = CONFIG["game"]["paddle_height"]
PADDLE_MARGIN = CONFIG["game"]["paddle_margin"]
PADDLE_SPEED = CONFIG["game"]["paddle_speed"]

# ai
AI_REACTION_DELAY_MS = CONFIG["ai"]["reaction_delay_ms"]
AI_MAX_SPEED = CONFIG["ai"]["max_speed"]
AI_TRACKING_NOISE = CONFIG["ai"]["tracking_noise"]
AI_BASE_ERROR = CONFIG["ai"]["base_error"]
AI_SMOOTHING = CONFIG["ai"]["smoothing_factor"]

# learning
NUM_BINS = CONFIG["learning"]["num_bins"]
LEARNING_RATE = CONFIG["learning"]["learning_rate"]
WEIGHT_DECAY = CONFIG["learning"]["weight_decay"]
MIN_CONFIDENCE = CONFIG["learning"]["min_confidence_for_anticipation"]
MAX_ANTICIPATION_OFFSET = CONFIG["learning"]["max_anticipation_offset"]
NOISE_REDUCTION_FACTOR = CONFIG["learning"]["noise_reduction_factor"]

# colors
COLOR_BG = tuple(CONFIG["colors"]["background"])
COLOR_PADDLE = tuple(CONFIG["colors"]["paddle"])
COLOR_BALL = tuple(CONFIG["colors"]["ball"])
COLOR_TEXT = tuple(CONFIG["colors"]["text"])
COLOR_ACCENT = tuple(CONFIG["colors"]["accent"])
COLOR_GRID = tuple(CONFIG["colors"]["grid"])

# derived
FIXED_DT = 1.0 / FPS
CENTER_X = SCREEN_WIDTH // 2
CENTER_Y = SCREEN_HEIGHT // 2
