"""Resolve, pin, checksum, and load the local GGUF model artifact."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from llama_cpp import Llama

from config import (
    MODEL_CTX,
    MODEL_FILE,
    MODEL_LOCAL_PATH,
    MODEL_REPO,
    MODEL_REVISION,
)
from experiment_provenance import sha256_file


def resolve_model_artifact() -> tuple[Path, dict]:
    """Resolve the configured model to an immutable file and checksum it."""
    if MODEL_LOCAL_PATH:
        path = Path(MODEL_LOCAL_PATH).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MODEL_LOCAL_PATH does not exist: {path}")
        source = "local_file"
        resolved_revision = None
    else:
        info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION)
        resolved_revision = info.sha
        if not resolved_revision:
            raise RuntimeError(f"Could not resolve immutable revision for {MODEL_REPO}")
        path = Path(
            hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                revision=resolved_revision,
            )
        )
        source = "huggingface_hub"

    metadata = {
        "source": source,
        "repository": MODEL_REPO if source == "huggingface_hub" else None,
        "filename": MODEL_FILE if source == "huggingface_hub" else path.name,
        "requested_revision": MODEL_REVISION if source == "huggingface_hub" else None,
        "resolved_revision": resolved_revision,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    return path, metadata


def load_local_model(seed: int) -> tuple[Llama, dict]:
    path, artifact = resolve_model_artifact()
    model = Llama(
        model_path=str(path),
        n_ctx=MODEL_CTX,
        n_gpu_layers=-1,
        seed=seed,
        verbose=False,
    )
    return model, artifact
