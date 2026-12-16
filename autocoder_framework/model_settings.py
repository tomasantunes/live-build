"""Model choice and API keys used by the project agent, saved in model_settings.json."""

import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "model_settings.json"

ABLITERATION_CHAT_URL = "https://api.abliteration.ai/v1/chat/completions"
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"

# provider: which API the agent calls. api_model: the model id sent to that API.
MODEL_CHOICES = {
    "abliterated-model-large-v2": {"provider": "abliteration", "api_model": "abliterated-model-large-v2"},
    "abliterated-model": {"provider": "abliteration", "api_model": "abliterated-model"},
    "abliterated-model-large-flash": {"provider": "abliteration", "api_model": "abliterated-model-large-flash"},
    "deepseek-flash": {"provider": "deepseek", "api_model": "deepseek-flash"},
    "deepseek-v4-pro": {"provider": "deepseek", "api_model": "deepseek-v4-pro"},
    "gpt-6.2-astra": {"provider": "openai", "api_model": "gpt-6.2-astra"},
    "gpt-6.2-sol": {"provider": "openai", "api_model": "gpt-6.2-sol"},
    "gpt-6.1-terra": {"provider": "openai", "api_model": "gpt-6.1-terra"},
    "gpt-6-luna": {"provider": "openai", "api_model": "gpt-6-luna"},
    "opus5.5": {"provider": "anthropic", "api_model": "claude-opus-5-5"},
}

PROVIDER_LABELS = {
    "abliteration": "abliteration.ai",
    "deepseek": "DeepSeek",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
}

_LOCK = threading.Lock()


def load_settings():
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    model = data.get("model") if data.get("model") in MODEL_CHOICES else ""
    raw_keys = data.get("api_keys") if isinstance(data.get("api_keys"), dict) else {}
    api_keys = {
        name: str(raw_keys[name]).strip()
        for name in MODEL_CHOICES
        if str(raw_keys.get(name) or "").strip()
    }
    return {"model": model, "api_keys": api_keys}


def save_settings(model, key_updates, keys_to_remove):
    """Save the model choice. Keys in key_updates replace saved ones; blank values keep them."""
    if model and model not in MODEL_CHOICES:
        raise ValueError("Unknown model.")

    with _LOCK:
        settings = load_settings()
        settings["model"] = model or ""
        for name in keys_to_remove:
            settings["api_keys"].pop(name, None)
        for name, value in key_updates.items():
            value = str(value or "").strip()
            if name in MODEL_CHOICES and value:
                settings["api_keys"][name] = value

        temp_path = SETTINGS_PATH.with_suffix(".tmp")
        temp_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        os.replace(temp_path, SETTINGS_PATH)
    return settings


def masked_key(value):
    if not value:
        return ""
    return f"saved, ends in {value[-4:]}" if len(value) > 8 else "saved"


def active_model_config():
    """The model the agent should use, or None to keep the .env OpenAI configuration."""
    settings = load_settings()
    name = settings["model"]
    if not name:
        return None

    choice = MODEL_CHOICES[name]
    api_key = settings["api_keys"].get(name, "")
    if not api_key and choice["provider"] == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key and choice["provider"] == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    return {
        "name": name,
        "provider": choice["provider"],
        "api_model": choice["api_model"],
        "api_key": api_key,
    }
