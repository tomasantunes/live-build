"""Model choice and API keys used by the project agent, saved in model_settings.json."""

import json
import os
import threading
from pathlib import Path

from autocoder_framework.private_files import write_private_text

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "model_settings.json"

CHAT_COMPLETION_URLS = {
    "abliteration": "https://api.abliteration.ai/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/chat/completions",
}

# provider: which API the agent calls. api_model: the model id sent to that API.
# text_only: the model rejects images, so it cannot read screenshots.
# quick_effort: the lowest reasoning effort the model accepts, for small questions that need
# a fast answer. abliterated-model-large-v2 accepts "none" but still reasons a little.
MODEL_CHOICES = {
    "abliterated-model-large-v2": {"provider": "abliteration", "api_model": "abliterated-model-large-v2", "text_only": True, "quick_effort": "none"},
    "abliterated-model": {"provider": "abliteration", "api_model": "abliterated-model", "quick_effort": "none"},
    "abliterated-model-large-flash": {"provider": "abliteration", "api_model": "abliterated-model-large-flash", "quick_effort": "none"},
    "deepseek-flash": {"provider": "deepseek", "api_model": "deepseek-flash", "quick_effort": "none"},
    "deepseek-v4-pro": {"provider": "deepseek", "api_model": "deepseek-v4-pro", "text_only": True, "quick_effort": "none"},
    "gpt-6.2-astra": {"provider": "openai", "api_model": "gpt-6.2-astra", "quick_effort": "low"},
    "gpt-6.2-sol": {"provider": "openai", "api_model": "gpt-6.2-sol", "quick_effort": "low"},
    "gpt-6.1-terra": {"provider": "openai", "api_model": "gpt-6.1-terra", "quick_effort": "none"},
    "gpt-6-luna": {"provider": "openai", "api_model": "gpt-6-luna", "quick_effort": "none"},
    "opus5.5": {"provider": "anthropic", "api_model": "claude-opus-5-5", "quick_effort": "low"},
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

        write_private_text(SETTINGS_PATH, json.dumps(settings, indent=2))
    return settings


def masked_key(value):
    if not value:
        return ""
    return f"saved, ends in {value[-4:]}" if len(value) > 8 else "saved"


def active_model_config():
    """The model chosen in Settings, or the .env OpenAI model when none is chosen."""
    settings = load_settings()
    name = settings["model"]
    if not name:
        return _env_model_config()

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
        "text_only": bool(choice.get("text_only")),
        "quick_effort": choice["quick_effort"],
        "from_env": False,
    }


def review_model_config(config):
    """The model for the regression review: OPENAI_REVIEW_MODEL only applies to the .env model."""
    if config["from_env"]:
        return _env_model_config("OPENAI_REVIEW_MODEL")
    return config


def vision_model_config(config):
    """The model that reads screenshots, or None when nothing configured can read images."""
    if config["from_env"]:
        return _env_model_config("OPENAI_VISION_MODEL")
    if not config["text_only"]:
        return config
    if os.getenv("OPENAI_VISION_MODEL", "").strip():
        return _env_model_config("OPENAI_VISION_MODEL")
    return None


def screenshots_error():
    """Why screenshots cannot be used with the current settings, or an empty string."""
    config = active_model_config()
    if vision_model_config(config):
        return ""
    return (
        f"{config['name']} cannot read images. Choose another model in Settings, "
        "or set OPENAI_VISION_MODEL in .env to read screenshots with an OpenAI model."
    )


def _env_model_config(override=""):
    name = (
        (os.getenv(override, "").strip() if override else "")
        or os.getenv("OPENAI_MODEL", "").strip()
        or os.getenv("OPENAI_DEFAULT_MODEL", "").strip()
        or "gpt-4.1-mini"
    )
    return {
        "name": name,
        "provider": "openai",
        "api_model": name,
        "api_key": os.getenv("OPENAI_API_KEY", "").strip(),
        "text_only": False,
        # Other models may reject the setting, so it is only sent to the ones listed above.
        "quick_effort": MODEL_CHOICES.get(name, {}).get("quick_effort", ""),
        "from_env": True,
    }
