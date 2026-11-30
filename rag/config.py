import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _read_int(name: str, default: int, *, minimum: int, maximum: int | None = None) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            constraint = f"at least {minimum}"
        else:
            constraint = f"between {minimum} and {maximum}"
        raise ValueError(f"{name} must be {constraint}.")
    return value


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DOCUMENT_DIR = DATA_DIR / "documents"
STORAGE_DIR = BASE_DIR / "storage"
INDEX_PATH = STORAGE_DIR / "faiss.index"
METADATA_PATH = STORAGE_DIR / "metadata.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = _read_int("TOP_K", 4, minimum=1, maximum=10)
CHUNK_SIZE = _read_int("CHUNK_SIZE", 900, minimum=1)
CHUNK_OVERLAP = _read_int("CHUNK_OVERLAP", 150, minimum=0)
if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
REQUEST_TIMEOUT_SECONDS = _read_int("REQUEST_TIMEOUT_SECONDS", 60, minimum=1, maximum=300)

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "")
