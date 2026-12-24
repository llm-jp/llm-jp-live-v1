"""文字の決め方。

毎フレーム 2 段で引く:
  1) 話すか黙るかの選択: PAD（黙る）/ EPAD（話し始め）/ 話す文字 を、モデル自身の確率（温度 1）で引く。直前が EPAD なら必ず話す文字。
  2) 話す文字: PAD・EPAD を除いた中で温度 temp・top-p で引く。
     repetition penalty（直近 rep_window_s 秒の自分の話す文字, CTRL 式）と n-gram 禁止（直近 ngram_window_s 秒の話す文字に
     すでにある ngram_block-gram を作るトークンを禁止）は話す文字だけにかける。
  ・ユーザーの番の中で話す文字が bc_max_tokens 個に達したら、ユーザーが bc_gap フレーム黙るまで PAD に固定する。
    公開の既定は bc_max_tokens = 1000000（= この固定は実質使わない）。
"""

from __future__ import annotations

import numpy as np
import torch

from llmjp_live.model import EPAD, PAD, RET
from llmjp_live.stream import log

FR_S = 0.08


class SamplePol:
    def __init__(self, temp=0.7, top_p=0.9, rep_window_s=3.0, rep_penalty=1.3, ngram_block=6, ngram_window_s=30.0,
                 bc_max_tokens=1000000, bc_gap=2, onset_boost=0.0, seed=0, device="cuda"):
        self.temp, self.top_p, self.rep_pen, self.n, self.boost = temp, top_p, rep_penalty, ngram_block, onset_boost
        self.rep_w, self.ng_w = int(round(rep_window_s / FR_S)), int(round(ngram_window_s / FR_S))
        self.bc_max, self.bc_gap = bc_max_tokens, bc_gap
        self.g = torch.Generator(device=device)
        self.g.manual_seed(seed + 7919)
        self.hist = []  # (フレーム番号, tok)
        self.f = 0
        self.bc, self.sil, self.locked = 0, bc_gap, False

    def _content(self, lg):
        x = lg.clone()
        x[PAD] = x[EPAD] = float("-inf")
        cont = [t for (fr, t) in self.hist if t not in (PAD, EPAD, RET) and fr >= self.f - self.ng_w]
        rec = list({t for (fr, t) in self.hist if t not in (PAD, EPAD, RET) and fr >= self.f - self.rep_w})
        if rec and self.rep_pen != 1.0:
            idx = torch.tensor(rec, device=x.device)
            v = x[idx]
            x[idx] = torch.where(v > 0, v / self.rep_pen, v * self.rep_pen)
        n1 = self.n - 1
        if self.n > 1 and len(cont) >= self.n:
            pre = cont[-n1:]
            blocked = list({cont[i + n1] for i in range(len(cont) - n1) if cont[i: i + n1] == pre})
            if blocked:
                x[torch.tensor(blocked, device=x.device)] = float("-inf")
        pr = torch.softmax(x / self.temp, -1)
        sp, si = pr.sort(descending=True)
        cs = sp.cumsum(-1)
        sp[(cs - sp) > self.top_p] = 0.0
        return int(si[torch.multinomial(sp, 1, generator=self.g)])

    def __call__(self, lg, last, voiced: bool) -> int:
        lg = lg.float()
        p = torch.softmax(lg, -1)
        pp, pe = float(p[PAD]), float(p[EPAD])
        self.sil = 0 if voiced else self.sil + 1
        if self.sil >= self.bc_gap:
            self.bc, self.locked = 0, False
        if last == EPAD:
            gate = "content"
        elif self.locked:
            gate = "pad"
        else:
            w = np.array([pp, pe * (1 + self.boost), max(0.0, 1.0 - pp - pe) * (1 + self.boost)], np.float64)
            u = float(torch.rand((), generator=self.g, device=self.g.device))
            c = np.cumsum(w / w.sum())
            gate = ("pad", "epad", "content")[int(np.searchsorted(c, u, side="right").clip(0, 2))]
        if gate == "pad":
            tok = PAD
        elif gate == "epad":
            tok = EPAD
        else:
            tok = self._content(lg)
            if self.sil < self.bc_gap:
                self.bc += 1
                if self.bc >= self.bc_max and not self.locked:
                    self.locked = True
                    log(f"[policy] user turn: {self.bc} content tokens during user speech -> PAD until silent {self.bc_gap} frames")
        self.hist.append((self.f, tok))
        if len(self.hist) > self.ng_w + 8:
            self.hist = self.hist[-(self.ng_w + 8):]
        self.f += 1
        return tok
