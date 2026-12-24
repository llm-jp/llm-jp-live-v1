"""LLM-jp-Live-v1: 日本語の全二重音声対話モデルの推論コード。"""

import os

# moshi 側の CUDA graph（Mimi の復号）は既定で使う。--no-mimi-graph（または環境変数 NO_CUDA_GRAPH=1）で切れる。
# 使っても出力は変わらない（12 分・9,050 フレームで文字・声のコード・波形が一致することを確かめた）。
os.environ.setdefault("NO_CUDA_GRAPH", "0")
