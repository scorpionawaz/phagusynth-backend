"""Global configuration for PharmaGuard-Synth."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_local_env() -> None:
    """Load key=value pairs from .env into os.environ for local/server runs (skip during pytest)."""
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        return
    for fname in (".env",):
        env_path = ROOT_DIR / fname
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'").strip()
            if val.lower().startswith("bearer "):
                val = val[7:].strip().strip('"').strip("'").strip()
            if key and val and key not in os.environ:
                os.environ[key] = val


_load_local_env()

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
        id="gemini-3.5-flash-lite",
        name="Gemini 3.5 Flash-Lite",
        provider="gemini",
        api_model="gemini-3.5-flash-lite",
        env_key="GEMINI_API_KEY",
        description="Google free-tier multimodal model via Gemini API",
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


_MODEL_ALIASES: Dict[str, str] = {}

_GEMINI_EXCLUDED_TOKENS = (
    "live",
    "realtime",
    "streaming",
    "native-audio",
    "dialog",
    "tts",
    "audio",
    "transcribe",
    "speech",
    "nano-banana",
    "imagen",
    "veo",
    "lyria",
    "embedding",
    "aqa",
    "decision",
    "robotics",
    "computer-use",
    "deep-research",
    "antigravity",
    "genie",
)

_GEMINI_TEXT_ONLY_LEGACY_IDS = frozenset({
    "gemini-pro",
    "gemini-1.0-pro",
    "gemini-1.0-pro-001",
    "gemini-1.0-pro-latest",
})


def is_eligible_gemini_vision_text_id(model_id: str) -> bool:
    """Return True only for Gemini image-input + text-output VLM IDs (excludes Live API, TTS, image-gen, embeddings, agents)."""
    mid = (model_id or "").strip().lower()
    if mid.startswith("models/"):
        mid = mid[7:]
    if not mid.startswith("gemini-"):
        return False
    if mid in _GEMINI_TEXT_ONLY_LEGACY_IDS:
        return False
    if mid.endswith("-image") or "-image-" in mid:
        return False
    if any(tok in mid for tok in _GEMINI_EXCLUDED_TOKENS):
        return False
    return True


def _format_gemini_display_name(model_id: str) -> str:
    parts = model_id.replace("models/", "").split("-")
    out: List[str] = []
    for p in parts:
        pl = p.lower()
        if pl == "it":
            out.append("IT")
        elif pl in ("pro", "flash", "lite", "latest", "preview", "exp", "omni"):
            out.append(pl.capitalize())
        elif pl == "gemini":
            out.append("Gemini")
        else:
            out.append(p.upper() if pl.isalpha() and len(pl) <= 3 else pl)
    return " ".join(out)


def resolve_model_id(model_id: str) -> str:
    clean = (model_id or "").strip()
    if clean.startswith("models/"):
        clean = clean[7:]
    return _MODEL_ALIASES.get(clean, clean)


def get_model_registry() -> Dict[str, VLMModelSpec]:
    return {m.id: m for m in AVAILABLE_VLM_MODELS}


def resolve_vlm_spec(model_id: str) -> VLMModelSpec | None:
    """Resolve static built-in VLM models or dynamically discovered Vision+Text Gemini models."""
    rid = resolve_model_id(model_id)
    static_spec = get_model_registry().get(rid)
    if static_spec:
        return static_spec
    if is_eligible_gemini_vision_text_id(rid):
        return VLMModelSpec(
            id=rid,
            name=_format_gemini_display_name(rid),
            provider="gemini",
            api_model=rid,
            env_key="GEMINI_API_KEY",
            description="Gemini image+text multimodal model verified for active API key",
        )
    return None


def has_live_api_key(model_id: str, override_keys: Dict[str, str] | None = None) -> bool:
    spec = resolve_vlm_spec(model_id)
    if not spec:
        return False
    if override_keys and spec.provider in override_keys:
        val = (override_keys.get(spec.provider) or "").strip()
        return bool(val)
    return bool((os.environ.get(spec.env_key) or "").strip())
