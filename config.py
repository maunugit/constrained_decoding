import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Model config (GGUF via llama.cpp)
MODEL_REPO = os.getenv("MODEL_REPO", "bartowski/Qwen2.5-7B-Instruct-GGUF")
MODEL_FILE = os.getenv("MODEL_FILE", "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")
MODEL_LOCAL_PATH = os.getenv("MODEL_LOCAL_PATH", "")
MODEL_CTX = int(os.getenv("MODEL_CTX", "2048"))

# Local generation config. These values are passed explicitly to llama.cpp so
# results do not depend on changing backend defaults.
GENERATION_VERSION = "llamacpp_sampling_v1_explicit"
LOCAL_GENERATION_SETTINGS = {
    "max_tokens": int(os.getenv("GENERATION_MAX_TOKENS", "32")),
    "temperature": float(os.getenv("GENERATION_TEMPERATURE", "0.2")),
    "top_p": float(os.getenv("GENERATION_TOP_P", "0.95")),
    "top_k": int(os.getenv("GENERATION_TOP_K", "40")),
    "min_p": float(os.getenv("GENERATION_MIN_P", "0.05")),
    "typical_p": float(os.getenv("GENERATION_TYPICAL_P", "1.0")),
    "repeat_penalty": float(os.getenv("GENERATION_REPEAT_PENALTY", "1.0")),
    "presence_penalty": float(os.getenv("GENERATION_PRESENCE_PENALTY", "0.0")),
    "frequency_penalty": float(os.getenv("GENERATION_FREQUENCY_PENALTY", "0.0")),
    "tfs_z": float(os.getenv("GENERATION_TFS_Z", "1.0")),
    "mirostat_mode": int(os.getenv("GENERATION_MIROSTAT_MODE", "0")),
    "mirostat_tau": float(os.getenv("GENERATION_MIROSTAT_TAU", "5.0")),
    "mirostat_eta": float(os.getenv("GENERATION_MIROSTAT_ETA", "0.1")),
}

# Anthropic stuff (for optional API-based baseline)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ANTHROPIC_MAX_TOKENS = int(os.getenv("ANTHROPIC_MAX_TOKENS", "32"))

# Experiment defaults
MAX_STEPS_PER_EPISODE = 50
DEFAULT_EPISODES = 20
DEFAULT_MODEL_SEED = int(os.getenv("MODEL_SEED", "123"))
DEFAULT_RANDOM_SEED = int(os.getenv("RANDOM_SEED", "123"))
