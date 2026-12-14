"""Curated Whisper base models and persistent system-wide selection."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable


@dataclass(frozen=True)
class PolicyModel:
    key: str
    display_name: str
    model_id: str
    runtime_model_name: str


POLICY_MODELS: Dict[str, PolicyModel] = {
    model.model_id: model
    for model in (
        PolicyModel("tiny", "Whisper Tiny", "openai/whisper-tiny", "tiny"),
        PolicyModel("base", "Whisper Base", "openai/whisper-base", "base"),
        PolicyModel("small", "Whisper Small", "openai/whisper-small", "small"),
        PolicyModel("medium", "Whisper Medium", "openai/whisper-medium", "medium"),
        PolicyModel(
            "large-v3",
            "Whisper Large-v3",
            "openai/whisper-large-v3",
            "large-v3",
        ),
        PolicyModel(
            "large-v3-turbo",
            "Whisper Large-v3 Turbo",
            "openai/whisper-large-v3-turbo",
            "large-v3-turbo",
        ),
    )
}
DEFAULT_POLICY_MODEL_ID = "openai/whisper-large-v3"


def available_policy_models() -> Iterable[PolicyModel]:
    return POLICY_MODELS.values()


def require_policy_model(model_id: str) -> PolicyModel:
    try:
        return POLICY_MODELS[model_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported Whisper base model: {model_id}") from exc


def policy_selection_path(output_root: Path) -> Path:
    override = os.environ.get("VOICEGRADER_POLICY_SELECTION_FILE", "").strip()
    return Path(override) if override else output_root / "system_policy.json"


def load_selected_policy_model(output_root: Path) -> PolicyModel:
    path = policy_selection_path(output_root)
    if not path.is_file():
        return POLICY_MODELS[DEFAULT_POLICY_MODEL_ID]
    data = json.loads(path.read_text(encoding="utf-8"))
    model_id = str(data.get("model_id", ""))
    return require_policy_model(model_id)


def save_selected_policy_model(output_root: Path, model_id: str) -> PolicyModel:
    model = require_policy_model(model_id)
    path = policy_selection_path(output_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"version": 1, **asdict(model)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return model
