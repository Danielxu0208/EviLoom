# Adapted from ATM-Bench (https://github.com/JingbiaoMei/ATM-Bench, MIT License),
# memqa/global_config.py: the subset of settings read by the image and video
# record generators. API keys are read from the environment only.
"""Settings for the item-record generators in ``atm_bench.records``."""

import os
from pathlib import Path

OUTPUT_DIR = Path("output")

OPENAI_CONFIG = {
    "provider": "openai",
    "model": "gpt-4o-mini",
    "api_key": os.environ.get("OPENAI_API_KEY", ""),
    "max_tokens": 1000,
    "temperature": 0.2,
    "timeout": 30,
}

VLLM_VL_CONFIG = {
    "provider": "vllm",
    "endpoint": "http://localhost:8000/v1/chat/completions",
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "api_key": os.environ.get("VLLM_API_KEY", ""),
    "max_tokens": 1000,
    "temperature": 0.2,
    "timeout": 60,
}

DEFAULT_PATHS = {
    "project_root": str(Path.cwd()),
    "data_dir": "data",
    "raw_memory_dir": "data/raw_memory",
    "output_dir": str(OUTPUT_DIR),
    "cache_dir": str(OUTPUT_DIR / "cache"),
    "logs_dir": str(OUTPUT_DIR / "logs"),
    "temp_dir": str(OUTPUT_DIR / "temp"),
    "image_data_dir": "data/raw_memory/image",
    "video_data_dir": "data/raw_memory/video",
}

PROCESSING_CONFIG = {
    "max_workers": 12,
    "batch_size": 1000,
    "cache_enabled": True,
    "max_concurrent_requests": 1000,
    "chunk_size": 5000,
    "max_retries": 3,
    "retry_delay": 5.0,
}

IMAGE_PROCESSING_CONFIG = {
    "supported_extensions": [".jpg", ".jpeg", ".png", ".tiff", ".bmp", ".webp", ".dng"],
    "max_image_size": 50 * 1024 * 1024,
    "max_total_pixels": 1_000_000,
}

OCR_CONFIG = {
    "enabled": True,
    "provider": "vision_model",
}

GEOCODING_CONFIG = {
    "enabled": True,
    "service": "nominatim",
    "rate_limit": 1.0,
    "timeout": 10,
    "language": "en",
    "cache_enabled": True,
}

OUTPUT_CONFIG = {
    "format": "json",
    "indent": 2,
    "ensure_ascii": False,
}

LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "date_format": "%Y-%m-%d %H:%M:%S",
    "file_rotation": True,
    "max_file_size": "10MB",
    "backup_count": 5,
}

ENTITY_CATEGORIES = {
    "person": ["person", "people", "individual", "celebrity", "friend", "family"],
    "location": ["city", "country", "landmark", "venue", "place", "address", "gps"],
    "organization": ["company", "business", "store", "restaurant", "institution"],
    "brand": ["brand", "logo", "product", "manufacturer"],
    "event": ["event", "occasion", "celebration", "meeting", "conference"],
    "date": ["date", "time", "timestamp", "when"],
    "object": ["item", "thing", "object", "equipment", "tool"],
    "activity": ["action", "activity", "sport", "hobby", "work"],
    "emotion": ["mood", "feeling", "emotion", "atmosphere"],
}
