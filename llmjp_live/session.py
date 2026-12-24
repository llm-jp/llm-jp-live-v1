"""1 接続（1 つの対話）の状態。

push24（ブラウザからの 24 kHz）/ push16（16 kHz）で声を入れ、ready() の間 step() を呼ぶと 1 フレームずつ
(文字 id, 送る文字列, システムの声 1920 サンプル @24 kHz or None) が返る。
声は codes[f] = semantic(f)・acoustic(f − 1) の遅れの形なので、2 フレーム目から 1 フレーム遅れで Mimi の
streaming decode に通す。
"""

from __future__ import annotations

import time

import numpy as np
import torch

from llmjp_live.audio import HOP, CausalVAD, IncWhisper, Resample24to16
from llmjp_live.model import EPAD, PAD, RET
from llmjp_live.stream import log


class Session:
    def __init__(self, m, tok, mimi, fast, policy_fn, seed: int = 0, vad_floor: float = 3e-3, max_frames: int = 9000,
                 enc_graph: bool = True):
        self.m, self.tok, self.mimi, self.fast, self.policy_fn = m, tok, mimi, fast, policy_fn
        self.dev = next(m.parameters()).device
        self.seed, self.max_frames = seed, max_frames
        self.enc = IncWhisper(m, graph=enc_graph)
        self.res = Resample24to16()
        self.vad = CausalVAD(vad_floor)
        self.x16 = np.zeros(0, np.float32)
        self.x16_0 = 0
        self.lat = []  # 1 フレームの所要 ms
        self._new_stream()
        mimi.reset_streaming()

    def _new_stream(self):
        self.fast.reset(self.seed)
        self.st = self.fast
        self.pol = self.policy_fn()
        self.pend_ids = []

    def push24(self, x24):
        self.push16(self.res.push(x24))

    def push16(self, x16):
        self.enc.push(x16)
        self.x16 = np.concatenate([self.x16, np.asarray(x16, np.float32)])

    def ready(self):
        return self.enc.ready()

    @torch.no_grad()
    def step(self):
        t0 = time.perf_counter()
        f = self.enc.t
        a = self.enc.next()  # ユーザーの声のベクトル（このフレーム）
        lo = f * HOP - self.x16_0
        xf = self.x16[lo: lo + HOP]
        v = bool(self.vad(xf))  # ユーザーが有声か
        if lo > 2 * HOP:
            self.x16 = self.x16[lo:]
            self.x16_0 += lo
        st = self.st
        tok_id = self.pol(st.logits(), st.toks[-1] if st.toks else -1, v)
        st.step(tok_id, a)
        pcm = None
        if st.n >= 2:
            c0, c1 = st.codes[-2], st.codes[-1]
            fr = torch.tensor([c0[0]] + c1[1:], device=self.dev)[None, :, None]  # フレーム n−2 の 8 段
            pcm = self.mimi.decode(fr)[0, 0].float().cpu().numpy()
        torch.cuda.synchronize()
        self.lat.append((time.perf_counter() - t0) * 1e3)
        text = ""
        if tok_id not in (PAD, EPAD, RET):
            self.pend_ids.append(tok_id)
            s = self.tok.decode(self.pend_ids)
            if "�" not in s or len(self.pend_ids) > 8:
                text, self.pend_ids = s, []
        if self.max_frames and st.n >= self.max_frames:  # 長すぎる接続は文脈を切って作り直す（既定 9000 = 12 分）
            log(f"stream reached {st.n} frames: restarting context")
            self._new_stream()
        return tok_id, text, pcm
