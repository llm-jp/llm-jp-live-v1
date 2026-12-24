"""wav を入れて、システムの返事を wav で出す（実時間のサーバと同じ計算を、録音済みの声で回す）。

ユーザーの声（モノラル, 何 Hz でも可。16 kHz に変換）を 80 ms ずつモデルに入れ、出てきたシステムの声と文字を保存する。
  out.wav   ステレオ 24 kHz（左 = ユーザー、右 = システム）
  out.txt   システムが出した文字（PAD は "·"、EPAD は "⟪E⟫"）

  python -m llmjp_live.offline --hf-repo llm-jp/llm-jp-live-v1 --input user.wav --output out.wav
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from llmjp_live.audio import HOP, LOOK
from llmjp_live.hub import resolve_model_dir
from llmjp_live.model import EPAD, PAD, RET, load, load_mimi
from llmjp_live.server import add_generation_args, add_memory_args, add_model_args, policy_factory, setup_memory
from llmjp_live.session import Session
from llmjp_live.stream import FastStream, log


def read16(path: str) -> np.ndarray:
    import soundfile as sf
    import torchaudio

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


def run(sess: Session, x16: np.ndarray, tail_s: float = 0.0):
    """x16 を全部入れて（後ろに tail_s 秒の無音を足して）回す → (文字 id の列, システムの声 24 kHz)。"""
    x = np.concatenate([x16, np.zeros(int(tail_s * 16000), np.float32), np.zeros(LOOK, np.float32)])
    sess.push16(x)
    ids, pcm = [], []
    while sess.ready():
        tok_id, _text, out = sess.step()
        ids.append(tok_id)
        if out is not None:
            pcm.append(out)
    return ids, (np.concatenate(pcm) if pcm else np.zeros(0, np.float32))


def stereo(user16: np.ndarray, sys24: np.ndarray, path: str):
    import soundfile as sf
    import torchaudio

    u = torchaudio.functional.resample(torch.from_numpy(user16), 16000, 24000).numpy() if len(user16) else np.zeros(0, np.float32)
    n = max(len(u), len(sys24))
    st = np.zeros((n, 2), np.float32)
    st[: len(u), 0] = u
    st[: len(sys24), 1] = sys24
    pk = np.abs(st).max() if n else 0
    if pk > 0.99:
        st *= 0.99 / pk
    sf.write(path, st, 24000)


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--input", required=True, help="ユーザーの声（wav）")
    ap.add_argument("--output", required=True, help="出力の wav（ステレオ: 左 = ユーザー、右 = システム）")
    ap.add_argument("--tail_s", type=float, default=3.0, help="入力の後ろに足す無音の秒数（最後の返事を聞くため）")
    add_generation_args(ap)
    add_memory_args(ap)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cuda", 0)
    m, tok, cfg = load(resolve_model_dir(a.model_dir, a.hf_repo), embed_on_cpu=setup_memory(a, dev))
    mimi = load_mimi(cfg)
    x16 = read16(a.input)
    n_fr = -(-(len(x16) + int(a.tail_s * 16000)) // HOP)
    fast = FastStream(m, min(a.max_frames, n_fr) + 2, seed=a.seed)
    sess = Session(m, tok, mimi, fast, policy_factory(a, dev), seed=a.seed, vad_floor=a.vad_floor, max_frames=a.max_frames)
    ids, sys24 = run(sess, x16, a.tail_s)
    stereo(np.concatenate([x16, np.zeros(int(a.tail_s * 16000), np.float32)]), sys24, a.output)
    txt = "".join("·" if t == PAD else "⟪E⟫" if t == EPAD else "" if t == RET else tok.decode([t]) for t in ids)
    with open(a.output.rsplit(".", 1)[0] + ".txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    lat = np.array(sess.lat)
    log(f"{len(ids)} frames ({len(ids) * 0.08:.1f} s) -> {a.output}; ms/frame p50 {np.median(lat):.1f} p90 {np.percentile(lat, 90):.1f}")


if __name__ == "__main__":
    main()
