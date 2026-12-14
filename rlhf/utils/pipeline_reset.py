"""Safe removal of files owned by the model-relative learning pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Iterable

from paths import PROJECT_ROOT, PathsConfig


def _managed_targets(paths: PathsConfig) -> Iterable[Path]:
    output_dir = Path(paths.output_dir)
    yield Path(paths.checkpoints_dir)
    yield Path(paths.latest_model_dir)
    yield Path(paths.reward_model_dir)
    yield output_dir / "tmp"
    yield output_dir / "asr_publications"


def clear_managed_learning_files(paths: PathsConfig) -> Dict[str, int]:
    """Remove only known model artifacts below the repository output root."""
    allowed_root = (PROJECT_ROOT / "_outputs").resolve()
    removed: Dict[str, int] = {}
    for target in _managed_targets(paths):
        resolved = target.resolve()
        if resolved == allowed_root or allowed_root not in resolved.parents:
            raise ValueError(f"Refusing to delete unmanaged path: {resolved}")
        if not resolved.exists():
            removed[str(resolved)] = 0
            continue
        file_count = sum(1 for child in resolved.rglob("*") if child.is_file())
        if resolved.is_dir():
            shutil.rmtree(resolved)
            resolved.mkdir(parents=True, exist_ok=True)
        else:
            resolved.unlink()
        removed[str(resolved)] = file_count
    return removed
