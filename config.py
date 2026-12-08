"""Global configuration for PharmaGuard-Synth."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.environ.get("PHARMAGUARD_OUTPUT_DIR", str(ROOT_DIR / "outputs")))
BATCHES_DIR = OUTPUT_DIR / "batches"
PREVIEWS_DIR = OUTPUT_DIR / "previews"
DB_PATH = Path(os.environ.get("PHARMAGUARD_DB_PATH", str(OUTPUT_DIR / "pharmaguard.db")))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BATCHES_DIR.mkdir(parents=True, exist_ok=True)
PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_cors_origins() -> List[str]:
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if not raw:
        return [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 512

WINDOWS_FONTS_DIR = Path(r"C:\Windows\Fonts")
FONT_BRAND_PATH = WINDOWS_FONTS_DIR / "bahnschrift.ttf"
FONT_CLINICAL_PATH = WINDOWS_FONTS_DIR / "arialbd.ttf"
FONT_DOTMATRIX_PATH = WINDOWS_FONTS_DIR / "OCRAEXT.TTF"
FONT_MONO_PATH = WINDOWS_FONTS_DIR / "consolab.ttf"


class VLMModelSpec(BaseModel):
    id: str
    name: str
    provider: str
    api_model: str
    env_key: str
    supports_live_api: bool = True
    description: str


AVAILABLE_VLM_MODELS: List[VLMModelSpec] = [
    VLMModelSpec(
        id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        provider="gemini",
        api_model="gemini-2.5-flash",
        env_key="GEMINI_API_KEY",
        description="Google frontier multimodal model via Gemini API",
    ),
    VLMModelSpec(
        id="gpt-4o",
        name="GPT-4o Vision",
        provider="openai",
        api_model="gpt-4o",
        env_key="OPENAI_API_KEY",
        description="OpenAI frontier vision-language model",
    ),
    VLMModelSpec(
        id="claude-3-7-sonnet",
        name="Claude 3.7 Sonnet",
        provider="anthropic",
        api_model="claude-3-7-sonnet-latest",
        env_key="ANTHROPIC_API_KEY",
        description="Anthropic multimodal model with spatial reasoning",
    ),
    VLMModelSpec(
        id="qwen2.5-vl-72b",
        name="Qwen 2.5 VL 72B",
        provider="qwen",
        api_model="qwen-vl-max",
        env_key="QWEN_API_KEY",
        description="Open-weights/DashScope vision-language flagship",
    ),
]


def get_model_registry() -> Dict[str, VLMModelSpec]:
    return {m.id: m for m in AVAILABLE_VLM_MODELS}


def has_live_api_key(model_id: str, override_keys: Dict[str, str] | None = None) -> bool:
    spec = get_model_registry().get(model_id)
    if not spec:
        return False
    if override_keys:
        val = (override_keys.get(spec.provider) or "").strip()
        if val:
            return True
    return bool((os.environ.get(spec.env_key) or "").strip())
