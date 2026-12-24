"""ユーザーの声の入口。

IncWhisper: Whisper エンコーダを 1 フレーム（80 ms）ずつ因果的に回し、接続部の出力 [4096] を作る。
  ・log-mel の下限は「その時点までの最大 − 8」（未来を見ない）
  ・自己注意はブロック因果（過去の位置全部 ＋ 自分の 4 位置）。層ごとの KV cache
  ・STFT の窓の半分（200 サンプル = 12.5 ms）だけ先の音を待つ
  ・30 秒（375 フレーム）ごとに区間を切り直す（学習と同じ切り方）
  ・config の encoder.overlap_frames = N > 0 のとき、2 つ目からの区間の頭に直前 N フレームの音声を重ねて通す
    （区間 0 = [0, 375)、区間 k ≥ 1 = 新しいフレーム [375 + (k−1)(375 − N), …) の頭に直前 N フレーム。
     重ねの分は層の KV cache を埋めるだけで、出力は捨てる。学習と同じ値にする。0 なら重ねなし）
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

HOP = 1280  # 16 kHz の 1 フレーム（80 ms）
MAX_FR = 375  # 30 秒の区間
PIECE = MAX_FR * HOP
NMEL = 3000
LOOK = 200  # フレーム t は区間の (t+1)·1280 + 200 サンプルまで要る


_SIDE_STREAMS: dict = {}
_REUSE = {"on": True}


def set_reuse_cuda_stream(on: bool):
    """side_stream が 1 本を使い回すか（True, 既定）、呼ぶたびに新しい stream を作るか（False）。"""
    _REUSE["on"] = bool(on)


def side_stream(dev) -> torch.cuda.Stream:
    """graph を撮る前の慣らしに使う側の stream（GPU ごとに 1 本を使い回す）。
    接続ごとに新しい stream を作ると、その stream 用の cuBLAS の作業領域（H200 で 32 MiB）が接続のたびに残って増えていく
    （stream は使い回されるので 16 接続ほどで止まるが、H200 で約 0.5 GB）。"""
    if not _REUSE["on"]:
        return torch.cuda.Stream(device=dev)
    k = torch.device(dev).index
    k = torch.cuda.current_device() if k is None else k
    if k not in _SIDE_STREAMS:
        _SIDE_STREAMS[k] = torch.cuda.Stream(device=dev)
    return _SIDE_STREAMS[k]


class IncWhisper:
    """push(16k) → ready() → next() で、フレームごとの [H]（connector − ucenter, bf16）を作る。"""

    def __init__(self, m, graph: bool = False):
        self.graph = graph
        self.G = None
        enc = m.encoder
        assert getattr(enc, "chunk", None) == 1
        self.m, self.wrap, self.e = m, enc, enc.model
        self.dev = next(self.e.parameters()).device
        self.dt = next(self.e.parameters()).dtype
        self.win = enc.window.float().to(self.dev)
        self.melf = enc.mel_filters.float().to(self.dev)  # [201, 128]
        cfg = self.e.config
        self.H, self.D = cfg.encoder_attention_heads, cfg.d_model
        self.Dh = self.D // self.H
        self.nl = len(self.e.layers)
        self.ucenter = m.ucenter
        self.ov = int(getattr(m, "cfg", {}).get("encoder", {}).get("overlap_frames", 0))
        assert 0 <= self.ov < MAX_FR, self.ov
        self.reset()

    def reset(self):
        self.x = np.zeros(0, np.float32)
        self.x0 = 0
        self.t = 0
        self._piece_reset()

    def _piece_reset(self):
        dev = self.dev
        self.mel = torch.zeros(128, NMEL, device=dev)
        self.nmel = 0
        self.runmax = None
        self.g1 = torch.zeros(1, self.D, NMEL, device=dev, dtype=self.dt)
        self.ng1 = 0
        if self.graph and self.G is not None:
            self.K.zero_()
            self.V.zero_()
            self.mask.fill_(torch.finfo(self.dt).min)
            return
        self.K = torch.zeros(self.nl, 1, self.H, NMEL // 2, self.Dh, device=dev, dtype=self.dt)
        self.V = torch.zeros_like(self.K)
        if self.graph:
            self.mask = torch.full((1, 1, 4, NMEL // 2), torch.finfo(self.dt).min, device=dev, dtype=self.dt)
            self.h_in = torch.zeros(1, 4, self.D, device=dev, dtype=self.dt)
            self.pidx = torch.arange(4, device=dev)
            self._capture()

    def _layers(self, h, p, K, V, mask):
        e, H, Dh = self.e, self.H, self.Dh
        hs = [h]
        for li, layer in enumerate(e.layers):
            sa = layer.self_attn
            r = h
            x = layer.self_attn_layer_norm(h)
            q = sa.q_proj(x).view(1, 4, H, Dh).transpose(1, 2)
            k = sa.k_proj(x).view(1, 4, H, Dh).transpose(1, 2)
            v = sa.v_proj(x).view(1, 4, H, Dh).transpose(1, 2)
            if mask is None:
                K[li, :, :, p: p + 4] = k
                V[li, :, :, p: p + 4] = v
                o = F.scaled_dot_product_attention(q, K[li, :, :, : p + 4], V[li, :, :, : p + 4])
            else:
                K[li].index_copy_(2, self.pidx, k)
                V[li].index_copy_(2, self.pidx, v)
                o = F.scaled_dot_product_attention(q, K[li], V[li], attn_mask=mask)
            h = r + sa.out_proj(o.transpose(1, 2).reshape(1, 4, self.D))
            r = h
            x = layer.final_layer_norm(h)
            h = r + layer.fc2(layer.activation_fn(layer.fc1(x)))
            hs.append(h)
        hs[-1] = e.layer_norm(h)
        f = self.wrap.mix(hs).reshape(1, 4 * self.D)
        a = self.m.connector(f[None])[0, 0]
        if self.ucenter is not None:
            a = a - self.ucenter.to(a.dtype)
        return a

    @torch.no_grad()
    def _capture(self):
        self.pidx.copy_(torch.arange(4, device=self.dev))
        self.mask[..., :4] = 0
        st = side_stream(self.dev)  # 接続ごとに新しい stream を作らない
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                self._layers(self.h_in, 0, self.K, self.V, self.mask)
        torch.cuda.current_stream().wait_stream(st)
        self.G = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.G):
            self.a_out = self._layers(self.h_in, 0, self.K, self.V, self.mask)
        self.K.zero_()
        self.V.zero_()
        self.mask.fill_(torch.finfo(self.dt).min)

    def push(self, x16: np.ndarray):
        self.x = np.concatenate([self.x, np.asarray(x16, np.float32)])

    def _geom(self, t):
        """フレーム t の区間: (区間の頭のサンプル p0, 区間の中の位置 tl, 区間の最初の新しいフレームか, 区間の頭の重ねのフレーム数)。"""
        ov = self.ov
        if ov == 0 or t < MAX_FR:
            p0, tl = (t // MAX_FR) * PIECE, t % MAX_FR
            return p0, tl, tl == 0, 0
        S = MAX_FR - ov
        new0 = MAX_FR + ((t - MAX_FR) // S) * S
        tl = t - new0 + ov
        return (new0 - ov) * HOP, tl, tl == ov, ov

    def _need(self, t):
        p0, tl, _, _ = self._geom(t)
        return p0 + min((tl + 1) * HOP + LOOK, PIECE)

    def ready(self) -> bool:
        return self.x0 + len(self.x) >= self._need(self.t)

    @torch.no_grad()
    def next(self):
        t = self.t
        p0, tl, start, npre = self._geom(t)
        if start:
            self._piece_reset()
            if p0 > self.x0:
                self.x = self.x[p0 - self.x0:]
                self.x0 = p0
        xp = self.x[p0 - self.x0:]
        if start and npre:
            self._prefix(xp, npre)
        h = self._front(xp, tl)
        p = 4 * tl
        # 4) 層（ブロック因果, KV cache）
        self.t += 1
        if not self.graph:
            return self._layers(h, p, self.K, self.V, None)
        self.h_in.copy_(h)
        self.pidx.copy_(torch.arange(p, p + 4, device=self.dev))
        self.mask[..., p: p + 4] = 0
        self.G.replay()
        return self.a_out.clone()

    def _front(self, xp, tl):
        """区間の中の位置 tl の log-mel → conv1 → conv2 ＋ 位置の埋め込み → [1, 4, D]。"""
        self._mel_conv1(xp, tl)
        e = self.e
        # 3) conv2（k3, s2, pad1）→ gelu
        g = self.g1[:, :, max(8 * tl - 1, 0): 8 * tl + 8]
        if tl == 0:
            g = F.pad(g, (1, 0))
        h = F.gelu(F.conv1d(g, e.conv2.weight, e.conv2.bias, stride=2)).permute(0, 2, 1)
        p = 4 * tl
        return h + e.embed_positions.weight[p: p + 4]

    def _prefix(self, xp, n):
        """区間の頭の重ね n フレーム（直前の区間の終わりの音声）をまとめて通し、層ごとの KV cache だけ埋める（出力は捨てる）。
        層はブロック因果（4 位置ごと）のマスクで 4n 位置を 1 回で回す（学習と同じ形）。"""
        e, H, Dh, dt = self.e, self.H, self.Dh, self.dt
        self._mel_conv1(xp, n - 1)
        g = F.pad(self.g1[:, :, : 8 * n], (1, 0))
        h = F.gelu(F.conv1d(g, e.conv2.weight, e.conv2.bias, stride=2)).permute(0, 2, 1)
        h = h + e.embed_positions.weight[: 4 * n]
        P = h.shape[1]
        blk = torch.arange(P, device=self.dev) // 4
        mask = torch.zeros(P, P, device=self.dev, dtype=dt)
        mask.masked_fill_(blk[None, :] > blk[:, None], torch.finfo(dt).min)
        mask = mask[None, None]
        for li, layer in enumerate(e.layers):
            sa = layer.self_attn
            r = h
            x = layer.self_attn_layer_norm(h)
            q = sa.q_proj(x).view(1, P, H, Dh).transpose(1, 2)
            k = sa.k_proj(x).view(1, P, H, Dh).transpose(1, 2)
            v = sa.v_proj(x).view(1, P, H, Dh).transpose(1, 2)
            self.K[li, :, :, :P] = k
            self.V[li, :, :, :P] = v
            if li == len(e.layers) - 1:
                break  # 最後の層の K, V まで要る。出力は捨てるので残りは回さない
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            h = r + sa.out_proj(o.transpose(1, 2).reshape(1, P, self.D))
            r = h
            x = layer.final_layer_norm(h)
            h = r + layer.fc2(layer.activation_fn(layer.fc1(x)))
        if self.graph:
            self.mask[..., :P] = 0

    def _mel_conv1(self, xp, tl):
        """log-mel と conv1 を、区間の中の位置 tl の分まで（まだのところだけ）作る。"""
        dev, dt, e = self.dev, self.dt, self.e
        # 1) log-mel（center=True の reflect、累積最大 − 8）
        j_hi = min(8 * tl + 8, NMEL - 1)
        if self.nmel <= j_hi:
            j0 = self.nmel
            idx = np.arange(j0 * 160 - 200, j_hi * 160 + 200)
            idx = np.where(idx < 0, -idx, idx)
            idx = np.where(idx >= PIECE, 2 * PIECE - 2 - idx, idx)
            seg = torch.from_numpy(np.ascontiguousarray(xp[idx])).to(dev)
            st = torch.stft(seg, 400, 160, window=self.win, center=False, return_complex=True)
            mag = st.abs() ** 2
            lg = torch.clamp(self.melf.T @ mag, min=1e-10).log10()
            mx = lg.amax(0).cummax(0).values
            if self.runmax is not None:
                mx = torch.maximum(mx, self.runmax)
            self.runmax = mx[-1]
            lg = torch.maximum(lg, mx[None] - 8.0)
            self.mel[:, j0: j_hi + 1] = (lg + 4.0) / 4.0
            self.nmel = j_hi + 1
        # 2) conv1（k3, pad1）→ gelu
        i_hi = 8 * tl + 7
        i0 = self.ng1
        lo, hi = i0 - 1, i_hi + 1
        mm = torch.zeros(128, hi - lo + 1, device=dev)
        a, b = max(lo, 0), min(hi, NMEL - 1)
        mm[:, a - lo: b - lo + 1] = self.mel[:, a: b + 1]
        self.g1[:, :, i0: i_hi + 1] = F.gelu(F.conv1d(mm[None].to(dt), e.conv1.weight, e.conv1.bias))
        self.ng1 = i_hi + 1


class Resample24to16:
    """24 kHz → 16 kHz（torchaudio.functional.resample を区切って, 全体を一度に変換したときと同じ値）。"""

    BLK, CTX, LA = 960, 48, 48

    def __init__(self):
        self.x = np.zeros(self.CTX, np.float32)
        self.pos = self.CTX

    def push(self, x24: np.ndarray) -> np.ndarray:
        import torchaudio

        self.x = np.concatenate([self.x, np.asarray(x24, np.float32)])
        out = []
        while self.pos + self.BLK + self.LA <= len(self.x):
            seg = torch.from_numpy(self.x[self.pos - self.CTX: self.pos + self.BLK + self.LA])
            y = torchaudio.functional.resample(seg, 24000, 16000).numpy()
            out.append(y[self.CTX * 2 // 3: self.CTX * 2 // 3 + self.BLK * 2 // 3])
            self.pos += self.BLK
        if self.pos > 4 * self.BLK:
            cut = self.pos - self.CTX
            self.x = self.x[cut:]
            self.pos -= cut
        return np.concatenate(out) if out else np.zeros(0, np.float32)


class CausalVAD:
    """有声の判定: フレームの RMS > max(floor, 0.1 × 過去 30 秒の RMS の p95)。"""

    def __init__(self, floor: float = 3e-3, rel: float = 0.1, win: int = 375):
        self.floor, self.rel, self.win, self.r = floor, rel, win, []

    def __call__(self, x: np.ndarray) -> bool:
        r = float(np.sqrt((x.astype(np.float64) ** 2).mean())) if len(x) else 0.0
        self.r.append(r)
        if len(self.r) > self.win:
            self.r = self.r[-self.win:]
        thr = max(self.floor, self.rel * float(np.percentile(self.r, 95)))
        return r > thr
