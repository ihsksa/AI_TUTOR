import os

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"

FAKE_MODELS = False

TOP_K = 4
MIN_SIM = float(os.getenv("MIN_SIM", "0.66"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.50"))

MAX_PDF_MB = 20

DATA_DIR = "data"