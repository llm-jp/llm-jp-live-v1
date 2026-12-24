"""公開リポジトリからのファイルの取得（モデルの重みと Web UI）。"""

from __future__ import annotations

import os
import tarfile

HF_REPO = "llm-jp/llm-jp-live-v1"
WEB_UI_REPO, WEB_UI_FILE = "kyutai/moshi-artifacts", "dist.tgz"


def resolve_model_dir(model_dir: str | None, hf_repo: str = HF_REPO) -> str:
    """手元のフォルダが指定されていればそれを、なければ Hugging Face Hub から取得したフォルダを返す。"""
    if model_dir:
        return model_dir
    from huggingface_hub import snapshot_download

    return snapshot_download(hf_repo, allow_patterns=["config.json", "model.safetensors"])


def resolve_web_ui(static: str | None) -> str:
    """手元の Web UI のフォルダが指定されていればそれを、なければ kyutai の Web UI を取得して展開したフォルダを返す。"""
    if static:
        return static
    from huggingface_hub import hf_hub_download

    tgz = hf_hub_download(WEB_UI_REPO, WEB_UI_FILE)
    root = os.path.dirname(tgz)
    dist = os.path.join(root, "dist")
    if not os.path.exists(os.path.join(dist, "index.html")):
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(root, filter="data")
    return dist
