import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    SECRET_KEY = "smart-academic-writing-assistant"
    BASE_DIR = BASE_DIR
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024
    MAX_EXTRACTED_TEXT_LENGTH = 20000
    HF_API_KEY = os.getenv("HF_API_KEY", "")
    HF_TOKEN = os.getenv("HF_TOKEN", "")
    HF_API_ENABLED = bool(HF_API_KEY or HF_TOKEN)
    HF_HUMANIZER_MODEL = os.getenv("HF_HUMANIZER_MODEL", "google/flan-t5-large")
    HF_DETECTOR_MODEL = os.getenv("HF_DETECTOR_MODEL", "facebook/bart-large-mnli")
    HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "deepseek-ai/DeepSeek-V4-Pro:novita")
