"""1 フレームずつの生成。

1 フレームの処理:
  1) 文字の決め方（policy）が、いま出ている logits から次の文字 tok を決める（policy.py）
  2) 声: Readout の出力と tok の埋め込みを条件に、depformer が Mimi の 8 段を順に引く（temp 0.8・top_k 250）
  3) 次の入力 = embed_s(tok) ＋ ユーザーの声のベクトル(f) ＋ sysaudio(声のコード) を LLM に 1 位置ぶん通し、
     次の logits と Readout の出力を作る
LLM の 1 位置の前向き・depformer の各段は CUDA graph。KV cache は HF の StaticCache を長さごと（512, 1024, …）に用意する
（短い文脈では短い箱で注意を取るので速い）。箱は全部、最大の長さ L の領域 1 本（層ごとに K・V）の先頭の view で、
位置が箱の長さを越えたら、その領域の中で中身を次の箱の並び（[KV head, 長さ, head 次元]）に並べ替える。
箱ごとに別々に確保すると、使わない箱の分（L = 9,002 で 1.8 GB）が余分にかかっていた。値は別々に確保したときと同じ。
"""

from __future__ import annotations

import time

import torch

from llmjp_live.audio import side_stream
from llmjp_live.model import BOS, DEP_Q, PAD_IDS


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class FastStream:
    def __init__(self, m, L: int, seed: int = 0, temp: float = 0.8, top_k: int = 250):
        from transformers import StaticCache

        self.m, self.L, self.temp, self.top_k, self.PAD_IDS, self.DEP_Q = m, L, temp, top_k, PAD_IDS, DEP_Q
        p = next(m.llm.model.layers.parameters())
        self.dev, self.dt = p.device, p.dtype
        cfg = m.llm.config
        H = cfg.hidden_size
        self.buckets = sorted({b for b in (512, 1024, 2048, 4096, 6144) if b < L} | {L})
        # KV の領域（層ごとに K・V 1 本ずつ、[KV head, L, head 次元] ぶん）。箱 b はその先頭 nkv·b·hd 個の view
        nkv = cfg.num_key_value_heads
        hd = getattr(cfg, "head_dim", None) or H // cfg.num_attention_heads
        self.nkv, self.hd = nkv, hd
        self.Kflat = [torch.zeros(nkv * L * hd, device=self.dev, dtype=self.dt) for _ in range(cfg.num_hidden_layers)]
        self.Vflat = [torch.zeros(nkv * L * hd, device=self.dev, dtype=self.dt) for _ in range(cfg.num_hidden_layers)]
        self.caches = []
        for b in self.buckets:
            c = StaticCache(config=cfg, max_batch_size=1, max_cache_len=b, device="meta", dtype=self.dt)  # 入れ物だけ（確保しない）
            c.key_cache = [f[: nkv * b * hd].view(1, nkv, b, hd) for f in self.Kflat]
            c.value_cache = [f[: nkv * b * hd].view(1, nkv, b, hd) for f in self.Vflat]
            self.caches.append(c)
        self.bi = 0
        self.cache = self.caches[0]
        self.e_buf = torch.zeros(1, 1, H, device=self.dev, dtype=self.dt)
        self.a_buf = torch.zeros(H, device=self.dev, dtype=torch.bfloat16)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.z = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.code = torch.zeros(1, DEP_Q, dtype=torch.long, device=self.dev)
        self.lg_buf = torch.zeros(cfg.vocab_size, device=self.dev)
        self.xr_buf = torch.zeros(1, H, device=self.dev)
        self.dlg = [None] * DEP_Q
        self.g = torch.Generator(device=self.dev)
        self.pool = torch.cuda.graph_pool_handle()
        self._capture()
        self.reset(seed)

    def _llm(self, emb):
        m = self.m
        out = m.llm.model(inputs_embeds=emb, past_key_values=self.cache, cache_position=self.pos, use_cache=True, output_hidden_states=True)
        hs = out.hidden_states
        self.lg_buf.copy_(m.logits_s(hs[-1][:, -1])[0])
        self.xr_buf.copy_(m.readout(tuple(t[:, -1:] for t in hs), self.z, self.z))

    def _pre(self):
        self._llm(self.e_buf)

    def _stepin(self):
        e = self.e_buf
        self._llm(e + self.a_buf.to(e.dtype)[None, None] + self.m.sysaudio(self.code).to(e.dtype)[None])

    def _dep(self, k):
        d = self.m.depth
        h = d.depformer(d._inputs(self.xr_buf, self.e_buf[0], self.code, k + 1))
        return d.linears[k](h[:, k]).float()

    def _graph(self, fn):
        st = side_stream(self.dev)  # Whisper と同じ 1 本を使う（起動時に 1 回だけだが、stream を増やさない）
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                out = fn()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = fn()
        return g, out

    @torch.no_grad()
    def _capture(self):
        t0 = time.time()
        self.g_steps = []
        for i, c in enumerate(self.caches):
            self.cache = c
            if i == 0:
                self.g_pre, _ = self._graph(self._pre)
            self.g_steps.append(self._graph(self._stepin)[0])
            c.reset()
        self.cache = self.caches[0]
        self.g_dep = []
        for k in range(self.DEP_Q):
            g, o = self._graph(lambda k=k: self._dep(k))
            self.g_dep.append(g)
            self.dlg[k] = o
        torch.cuda.synchronize()
        log(f"FastStream: captured graphs (buckets {self.buckets}) in {time.time() - t0:.1f}s")

    def _embed(self, tok_id: int):
        """m.embed_s と同じ値（PAD / EPAD は学習した行）。"""
        m = self.m
        if tok_id in self.PAD_IDS:
            self.e_buf.copy_(m.tpad.emb[tok_id - self.PAD_IDS[0]].to(self.dt)[None, None])
        elif m.cpu_embed is not None:  # embed_tokens が CPU のとき: 1 行（8 KB）を GPU へ写す
            self.e_buf.copy_(m.cpu_embed[int(tok_id)].view(1, 1, -1))
        else:
            self.e_buf.copy_(m.embed(torch.tensor([[int(tok_id)]], device=self.dev)))

    @torch.no_grad()
    def reset(self, seed: int = 0):
        for c in self.caches:
            c.reset()
        self.bi = 0
        self.cache = self.caches[0]
        self.g.manual_seed(seed)
        self.toks, self.codes = [], []
        self._embed(BOS)
        self.pos.fill_(0)
        self.g_pre.replay()

    @property
    def n(self):
        return len(self.toks)

    def logits(self):
        return self.lg_buf

    @torch.no_grad()
    def step(self, tok_id: int, a_f):
        if self.n + 1 >= self.L:
            raise RuntimeError("FastStream: KV cache full")
        self._embed(tok_id)
        out = self.code
        out.zero_()
        for k in range(self.DEP_Q):  # 声: 8 段を順に（temp・top_k で引く）
            self.g_dep[k].replay()
            v, ix = (self.dlg[k] / self.temp).topk(self.top_k, -1)
            pr = v.softmax(-1)
            out[:, k] = ix.gather(1, torch.multinomial(pr, 1, generator=self.g))[:, 0]
        self.a_buf.copy_(a_f)
        self.toks.append(int(tok_id))
        self.codes.append([int(x) for x in out[0].tolist()])
        self.pos.fill_(self.n)  # 入力の位置: BOS = 0、フレーム i = i + 1
        if self.n >= self.buckets[self.bi]:
            b0 = self.buckets[self.bi]
            self.bi += 1
            self.cache = self.caches[self.bi]
            self._move(b0, self.buckets[self.bi])
        self.g_steps[self.bi].replay()

    @torch.no_grad()
    def _move(self, b0: int, b1: int):
        """箱 b0 → b1: 領域の中で [nkv, b0, hd] の並びを [nkv, b1, hd] に並べ替え、後ろを 0 にする（別々の箱に写したときと同じ中身）。"""
        nkv, hd = self.nkv, self.hd
        for flat in (*self.Kflat, *self.Vflat):
            old = flat[: nkv * b0 * hd].view(nkv, b0, hd).clone()
            new = flat[: nkv * b1 * hd].view(nkv, b1, hd)
            new[:, :b0].copy_(old)
            new[:, b0:].zero_()
            del old
