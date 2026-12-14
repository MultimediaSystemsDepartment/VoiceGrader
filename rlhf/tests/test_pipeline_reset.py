from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from paths import PathsConfig
from storage.schema import (
    Annotation,
    AnnotationSession,
    AudioFile,
    CanarySet,
    HypothesisPair,
)
from utils import pipeline_reset
from utils import asr_control
from utils.asr_control import switch_asr_base_model
from utils.pipeline_reset import clear_managed_learning_files
from utils.policy_models import (
    load_selected_policy_model,
    require_policy_model,
    save_selected_policy_model,
)


def test_policy_model_catalogue_persists_only_curated_multilingual_models(
    tmp_path: Path,
) -> None:
    selected = save_selected_policy_model(tmp_path, "openai/whisper-medium")
    assert selected.key == "medium"
    assert load_selected_policy_model(tmp_path).model_id == "openai/whisper-medium"
    with pytest.raises(ValueError, match="Unsupported"):
        require_policy_model("openai/whisper-medium.en")
    with pytest.raises(ValueError, match="Unsupported"):
        save_selected_policy_model(tmp_path, "organization/arbitrary-model")


def test_learning_reset_preserves_shared_state_and_removes_model_state(store) -> None:
    audio = AudioFile.new("audio/test.wav", "admedvoice", "test")
    held = AudioFile.new("audio/held.wav", "admedvoice", "held")
    store.insert_audio_file(audio)
    store.insert_audio_file(held)
    pair = HypothesisPair.new(
        audio.id, "first", "second", "beam", "sample", "openai/whisper-large-v3"
    )
    store.insert_hypothesis_pair(pair)
    session = AnnotationSession.new("Expert", "test-machine")
    store.open_session(session)
    annotation = Annotation.new(session.id, pair.id, "a", correction_text="corrected")
    store.insert_annotation(annotation)
    canary = CanarySet.new("Frozen monitor", 7, "explicit", target_size=1)
    store.create_canary_set(canary, audio_ids=[held.id])
    store.create_annotator_account("expert", "Expert", 1, "salt", "hash")
    store.set_setting("max_concurrent_sessions", "17")
    store.set_setting("show_reference", "true")

    before = store.reset_learning_state("openai/whisper-medium")

    assert before["annotations"] == 1
    assert store.get_audio_file(audio.id) is not None
    assert store.get_canary_set(canary.id) is not None
    assert store.get_annotator_account("expert") is not None
    after = store.learning_reset_preview()
    assert after["annotations"] == 0
    assert after["hypothesis_pairs"] == 0
    assert store.get_setting("max_concurrent_sessions") == "17"
    assert store.get_setting("show_reference") == "true"
    assert store.get_setting("policy_base_model_id") == "openai/whisper-medium"
    assert store.get_setting("system_restart_required") == "true"
    assert store.get_setting("queue_refill_requested") == "true"
    assert store.get_setting("queue_refill_status") == "queued"


def test_learning_reset_refuses_active_annotation_sessions(store) -> None:
    store.upsert_session("active", "Expert")
    with pytest.raises(RuntimeError, match="annotation session"):
        store.reset_learning_state("openai/whisper-medium")


def test_file_cleanup_is_limited_to_managed_output_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline_reset, "PROJECT_ROOT", tmp_path)
    output = tmp_path / "_outputs" / "large-v3"
    export = tmp_path / "_exports" / "models" / "saved" / "adapter_config.json"
    export.parent.mkdir(parents=True)
    export.write_text("{}")
    paths = PathsConfig(
        output_dir=str(output),
        db_path=str(output / "feedback.sqlite"),
        checkpoints_dir=str(output / "checkpoints"),
        latest_model_dir=str(output / "latest"),
        reward_model_dir=str(output / "reward_model"),
    )
    for directory in (
        Path(paths.checkpoints_dir),
        Path(paths.latest_model_dir),
        Path(paths.reward_model_dir),
        output / "tmp",
        output / "asr_publications",
    ):
        directory.mkdir(parents=True)
        (directory / "artifact.bin").write_bytes(b"x")

    removed = clear_managed_learning_files(paths)

    assert sum(removed.values()) == 5
    assert export.is_file()
    assert all(
        directory.is_dir() and not any(directory.iterdir())
        for directory in (
            Path(paths.checkpoints_dir),
            Path(paths.latest_model_dir),
            Path(paths.reward_model_dir),
            output / "tmp",
            output / "asr_publications",
        )
    )


def test_asr_switch_waits_for_service_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Headers:
        @staticmethod
        def get_content_type() -> str:
            return "application/json"

    class Response(io.BytesIO):
        headers = Headers()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    token = tmp_path / "bridge-token"
    token.write_text("a" * 64)
    monkeypatch.setenv("VOICEGRADER_ASR_URL", "http://asr:8000")
    monkeypatch.setenv("VOICEGRADER_BRIDGE_TOKEN_FILE", str(token))
    calls = []

    def open_url(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.URLError("ASR DNS is not ready")
        if len(calls) == 2:
            return Response(
                json.dumps({"reload": {"available": True}}).encode("utf-8")
            )
        return Response(
            json.dumps(
                {
                    "base_model_id": "openai/whisper-medium",
                    "state": "stock",
                    "loaded_publication_id": None,
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(asr_control.urllib.request, "urlopen", open_url)
    monkeypatch.setattr(asr_control.time, "sleep", lambda _: None)

    status = switch_asr_base_model(
        "openai/whisper-medium", readiness_timeout_s=5
    )

    assert status["base_model_id"] == "openai/whisper-medium"
    assert len(calls) == 3
