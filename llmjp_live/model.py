"""LLM-jp-Live-v1 のモデル本体（推論専用）。

全体の流れ（1 フレーム = 80 ms）:
  ユーザーの声 16 kHz → Whisper-large-v3 エンコーダ（凍結, 80 ms のブロック因果）→ 33 層の softmax 混合 → 4 位置を連結（5120 次元）
  → 接続部（LayerNorm → 4096 → GELU → 4096 → RMSNorm × text_rms × gain）− ucenter
  入力 = 文字の埋め込み ＋ ユーザーの声のベクトル ＋ gate × Σ_k emb_k(前のフレームの声のコード)
  → llm-jp-4-8b-instruct（凍結）＋ LoRA r64 → 次の文字（PAD / EPAD の 2 行は学習した行）
  → Readout（層 16〜32 の混合）→ depformer（moshiko 由来, 6 層）→ Mimi のコード 8 段 → Mimi デコーダ → 24 kHz
"""

from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

# 文字の特別な id（llm-jp-4 の語彙。EPAD = <|reserved_006|>・PAD = <|reserved_007|>）
# RET = <|return|>（llm-jp-4 の返事の終わりの印。このモデルでは終わりの印として使わず、出ても表示しない）
BOS, RET, EPAD, PAD = 1, 2, 14, 15
PAD_IDS = (EPAD, PAD)
# 声（Mimi）
DEP_Q, CARD, DEP_DIM = 8, 2048, 1024
READ_LAYERS = tuple(range(16, 33))

WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"


# ───────────────────────── LoRA（推論のみ） ─────────────────────────
class LoRALinear(nn.Module):
    """y = W x + scale · B A x（rsLoRA: scale = α / √r）。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / math.sqrt(r)
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        y = self.base(x)
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return y + (x @ a.t() @ b.t()) * self.scale


def apply_lora(model: nn.Module, r: int, alpha: float, targets) -> int:
    n = 0
    for _name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r, alpha))
                n += 1
    return n


# ───────────────────────── 接続部 ─────────────────────────
class RMSNorm(nn.Module):
    def __init__(self, d: int, affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d)) if affine else None

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            x = x * self.weight.float()
        return x.to(dt)


class Connector(nn.Module):
    """LayerNorm(d_in) → Linear(d_in → d_out) → GELU → Linear(d_out → d_out) → RMSNorm（affine なし）× (text_rms · gain)。"""

    def __init__(self, d_in: int, d_out: int = 4096):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in)
        self.inp = nn.Linear(d_in, d_out)
        self.out = nn.Linear(d_out, d_out)
        self.out_norm = RMSNorm(d_out, affine=False)
        self.register_buffer("text_rms", torch.tensor(1.0), persistent=True)
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.inp.weight.dtype
        n = self.in_norm
        x = F.layer_norm(x.float(), n.normalized_shape, n.weight.float(), n.bias.float(), n.eps).to(dt)
        h = self.out(F.gelu(self.inp(x)))
        h = self.out_norm(h)
        return h * (self.text_rms.to(h.dtype) * self.gain.to(h.dtype))


# ───────────────────────── Whisper エンコーダ（80 ms のブロック因果） ─────────────────────────
class LayerMix(nn.Module):
    """全層（埋め込み＋31 層＋最終 layer_norm 後 = 33 本）の softmax 重み付き和。"""

    def __init__(self, n_layers: int):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))

    def forward(self, hs):
        w = self.layer_logits.float().softmax(0)
        out = None
        for i, h in enumerate(hs):
            t = h.float() * w[i]
            out = t if out is None else out + t
        return out


class WhisperC1(nn.Module):
    """openai/whisper-large-v3 のエンコーダ（凍結）。1 フレーム（4 位置 = 80 ms）ごとのブロック因果で使う。
    逐次の計算そのものは llmjp_live.audio.IncWhisper が行う（ここは重みと log-mel の部品を持つだけ）。"""

    chunk = 1
    k = 4

    def __init__(self, repo: str, revision: str | None = None):
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel

        m = WhisperModel.from_pretrained(repo, revision=revision, torch_dtype=torch.bfloat16)
        self.model = m.encoder
        del m
        self.model.requires_grad_(False)
        fe = WhisperFeatureExtractor.from_pretrained(repo, revision=revision)
        self.n_fft = fe.n_fft
        # 学習時と同じく、モデル全体を bf16 に変換するときにこの 2 つも bf16 に丸められる（逐次の計算は .float() で使う）
        self.register_buffer("mel_filters", torch.tensor(fe.mel_filters, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.d = self.model.config.d_model
        self.mix = LayerMix(self.model.config.encoder_layers + 1)

    @property
    def d_in(self):
        return self.d * self.k


# ───────────────────────── 声の部分（Mimi 8 段） ─────────────────────────
def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class PadTokens(nn.Module):
    """EPAD / PAD の入力の埋め込みと出力の行（学習した 2 行）。"""

    def __init__(self, dim: int):
        super().__init__()
        self.emb = nn.Parameter(torch.zeros(2, dim))
        self.head = nn.Parameter(torch.zeros(2, dim))


class SysAudio(nn.Module):
    """自分（システム）の声の入力: gate × Σ_k emb_k(codes_k)。"""

    def __init__(self, dim: int = 4096):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(CARD + 1, dim) for _ in range(DEP_Q)])
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        x = None
        for k, e in enumerate(self.emb):
            v = e(codes[:, k])
            x = v if x is None else x + v
        return x * self.gate.to(x.dtype)


class Readout(nn.Module):
    """depformer の入力: LLM の hidden_states[16..32] を各 RMS 正規化 → softmax 重みで混合 → RMS 正規化 × alpha。"""

    def __init__(self, dim: int = 4096, layers=READ_LAYERS):
        super().__init__()
        self.layers = tuple(layers)
        self.logits = nn.Parameter(torch.zeros(len(self.layers)))
        self.alpha = nn.Parameter(torch.ones(dim))

    def forward(self, hs, b: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        w = self.logits.float().softmax(0)
        x = None
        for i, l in enumerate(self.layers):
            v = _rms(hs[l][b, p]) * w[i]
            x = v if x is None else x + v
        return _rms(x) * self.alpha.float()


def depformer_kwargs() -> dict:
    """moshi.models.LMModel が depformer に渡す引数（moshiko と同じ形）。"""
    return dict(d_model=DEP_DIM, dim_feedforward=int(4.125 * 1024), norm="rms_norm_f32", num_layers=6, num_heads=16, causal=True,
                layer_scale=None, context=None, max_period=10000, gating="silu", positional_embedding="none", weights_per_step=DEP_Q)


class Depth(nn.Module):
    """Moshi の depformer（dim 1024・6 層・16 heads・段ごとの重み）。文字の条件は text_proj（4096 → 1024）。"""

    def __init__(self, dim: int = 4096):
        super().__init__()
        from moshi.modules.transformer import StreamingTransformer

        self.depformer_in = nn.ModuleList([nn.Linear(dim, DEP_DIM, bias=False) for _ in range(DEP_Q)])
        self.text_proj = nn.Linear(dim, DEP_DIM, bias=True)
        self.depformer_emb = nn.ModuleList([nn.Embedding(CARD + 1, DEP_DIM) for _ in range(DEP_Q - 1)])
        self.depformer = StreamingTransformer(**depformer_kwargs())
        self.depformer.set_streaming_propagate(False)
        self.linears = nn.ModuleList([nn.Linear(DEP_DIM, CARD, bias=False) for _ in range(DEP_Q)])

    def _inputs(self, x: torch.Tensor, t_emb: torch.Tensor, prev: torch.Tensor, n: int) -> torch.Tensor:
        """段 0..n−1 の入力 [N, n, 1024]。段 0 は文字の条件、段 k は段 k−1 のコード。"""
        dt = self.depformer_in[0].weight.dtype
        x, t_emb = x.to(dt), t_emb.to(dt)
        ins = []
        for k in range(n):
            last = self.text_proj(t_emb) if k == 0 else self.depformer_emb[k - 1](prev[:, k - 1])
            ins.append(self.depformer_in[k](x) + last)
        return torch.stack(ins, 1)


# ───────────────────────── 全体 ─────────────────────────
class LLMJPLive(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.cfg = cfg
        llm, enc = cfg["llm"], cfg["encoder"]
        self.llm = AutoModelForCausalLM.from_pretrained(llm["repo"], revision=llm.get("revision"), torch_dtype=torch.bfloat16,
                                                        attn_implementation="sdpa")
        self.llm.requires_grad_(False)
        self.llm.config.use_cache = False
        self.encoder = WhisperC1(enc["repo"], enc.get("revision"))
        hidden = self.llm.config.hidden_size
        self.connector = Connector(self.encoder.d_in, hidden)
        lc = cfg["lora"]
        self.n_lora = apply_lora(self.llm, lc["r"], lc["alpha"], tuple(lc["targets"]))
        self.tpad = PadTokens(hidden)
        self.sysaudio = SysAudio(hidden)
        self.readout = Readout(hidden)
        self.depth = Depth(hidden)
        self.ucenter = nn.Parameter(torch.zeros(hidden))  # ユーザーの声のベクトルから引く値（このモデルでは 0）
        self.requires_grad_(False)
        self.cpu_embed = None  # embed_tokens を CPU に置いたときの重み（load(embed_on_cpu=True)）

    # ── 部品 ──
    def embed(self, ids):
        if self.cpu_embed is not None:  # embed_tokens を CPU に置いたとき: 行を引いて GPU へ写す（値は同じ）
            return self.cpu_embed[ids.cpu()].to(ids.device)
        return self.llm.get_input_embeddings()(ids)

    def embed_s(self, ids):
        """文字の埋め込み（EPAD / PAD は学習した行）。"""
        e = self.embed(ids)
        m = (ids == PAD_IDS[0]) | (ids == PAD_IDS[1])
        if not bool(m.any()):
            return e
        rep = self.tpad.emb[(ids - PAD_IDS[0]).clamp(0, 1)].to(e.dtype)
        return torch.where(m.unsqueeze(-1), rep, e)

    def logits_s(self, h):
        """次の文字の logits（fp32。EPAD / PAD の 2 列は学習した行）。"""
        lg = self.llm.lm_head(h).float()
        lg[..., PAD_IDS[0]: PAD_IDS[1] + 1] = h.float() @ self.tpad.head.float().t()
        return lg

    # ── 読み込み ──
    @staticmethod
    def is_trained(name: str) -> bool:
        """公開する重みに入っている（= 学習した）パラメータか。凍結の LLM・Whisper 本体は入れない。"""
        return "lora_" in name or name.startswith(("connector.", "tpad.", "encoder.mix.", "sysaudio.", "depth.", "readout.", "ucenter"))

    @torch.no_grad()
    def load_trained(self, path: str) -> int:
        from safetensors.torch import load_file

        sd = load_file(path)
        own = dict(self.named_parameters())
        want = {n for n in own if self.is_trained(n)}
        got = set(sd) - {"connector.text_rms"}
        assert got == want, f"重みの名前が合わない: 足りない {sorted(want - got)[:5]} / 余り {sorted(got - want)[:5]}"
        self.connector.text_rms.copy_(sd["connector.text_rms"].to(self.connector.text_rms.dtype))
        for n in got:
            assert own[n].shape == sd[n].shape, (n, own[n].shape, sd[n].shape)
            own[n].copy_(sd[n].to(own[n].dtype))
        return len(sd)


def load(model_dir: str, device: str = "cuda:0", embed_on_cpu: bool = False):
    """model_dir（config.json と model.safetensors）→ (モデル, tokenizer, cfg)。モデルは bf16・eval。

    embed_on_cpu: LLM の embed_tokens（196,608 × 4096, bf16 で 1.6 GB）を GPU に載せず CPU の普通のメモリに置く。
      1 フレームに 1 行（8 KB）引いて GPU へ写すだけなので、出力も速さも変わらない。GPU のメモリが 1.6 GB 減り、CPU 側が 1.6 GB 増える。
    """
    from transformers import AutoTokenizer

    cfg = json.load(open(os.path.join(model_dir, CONFIG_NAME), encoding="utf-8"))
    m = LLMJPLive(cfg)
    n = m.load_trained(os.path.join(model_dir, WEIGHTS_NAME))
    print(f"[load] {n} tensors from {model_dir} (LoRA on {m.n_lora} Linear layers)", flush=True)
    if embed_on_cpu:  # GPU に移す前に外しておく（GPU に一度も載せない）
        emb = m.llm.get_input_embeddings()
        # clone: 読み込んだ重みは safetensors のファイルの写し（mmap）の上にあることがあり、その一部を持ち続けると
        # ファイル全体（約 5 GB）が CPU 側のメモリに残る。自前の 1.6 GB にしてから持つ
        m.cpu_embed = emb.weight.data.to(torch.bfloat16).clone()
        emb.weight = nn.Parameter(torch.empty(0, m.cpu_embed.shape[1], dtype=torch.bfloat16), requires_grad=False)
    # 学習時と同じく、読み込んだ後にモデル全体を bf16 にする（Whisper の mel_filters / window もここで bf16 に丸められる）
    m = m.to(torch.device(device), torch.bfloat16).eval()
    use_gqa_attention(m)
    tok = AutoTokenizer.from_pretrained(cfg["llm"]["repo"], revision=cfg["llm"].get("revision"))
    return m, tok, cfg


def load_mimi(cfg: dict, device: str = "cuda:0"):
    """声の復元器 Mimi（kyutai/moshiko-pytorch-bf16 に同梱）。1 フレームずつの streaming decode にしておく。"""
    from huggingface_hub import hf_hub_download
    from moshi.models.loaders import get_mimi

    mc = cfg["mimi"]
    mimi = get_mimi(hf_hub_download(mc["repo"], mc["file"], revision=mc.get("revision")), device=torch.device(device))
    mimi.streaming_forever(1)
    return mimi


# ───────────────────────── 注意（1 位置の decode）を repeat_kv なしで ─────────────────────────
GQA_ATTN = "sdpa_gqa1"


def _gqa1_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    """1 位置の decode（q_len = 1）では、同じ KV head を使う n_rep 個の query head を「n_rep 個の query 位置」として
    SDPA に渡す（KV を n_rep 倍に写す repeat_kv が要らない）。それ以外（q_len > 1 など）は transformers の sdpa のまま。"""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    b, h, q, d = query.shape
    kvh = key.shape[1]
    if q != 1 or kvh == h or attention_mask is None or dropout:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
    n_rep = h // kvh
    q2 = query.reshape(b, kvh, n_rep, d)
    mask = attention_mask[:, :, :, : key.shape[-2]].expand(b, 1, n_rep, key.shape[-2])
    o = F.scaled_dot_product_attention(q2, key.contiguous(), value.contiguous(), attn_mask=mask, dropout_p=0.0, scale=scaling)
    return o.reshape(b, h, 1, d).transpose(1, 2).contiguous(), None


def use_gqa_attention(m) -> bool:
    """LLM の注意を _gqa1_attention に切り替える。transformers の版・関数が想定（4.48 の LlamaAttention が
    ALL_ATTENTION_FUNCTIONS を引く形）と違う、または試しの計算が合わないときは、警告を出して元の sdpa のまま使う。"""

    def warn(why):
        print(f"[attn] WARNING: repeat_kv なしの注意を使わず、元の sdpa で計算します（{why}）", flush=True)
        return False

    try:
        import inspect

        import transformers
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if not transformers.__version__.startswith("4.48."):
            return warn(f"transformers {transformers.__version__} は未確認の版（確かめたのは 4.48.3）")
        cfg = m.llm.config
        if getattr(cfg, "_attn_implementation", None) != "sdpa":
            return warn(f"attn_implementation が {getattr(cfg, '_attn_implementation', None)}")
        attn = m.llm.model.layers[0].self_attn
        if "ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]" not in inspect.getsource(type(attn).forward):
            return warn(f"{type(attn).__name__}.forward が想定の形でない")
        # 試しの計算: 実際と同じ形（1 位置、StaticCache の箱 512、先頭 300 位置だけ見える mask）で元の sdpa と比べる
        p = next(m.llm.model.layers.parameters())
        g = torch.Generator(device=p.device).manual_seed(0)
        h, kvh = cfg.num_attention_heads, cfg.num_key_value_heads
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // h
        qq = torch.randn(1, h, 1, d, device=p.device, dtype=p.dtype, generator=g)
        kk = torch.randn(1, kvh, 512, d, device=p.device, dtype=p.dtype, generator=g)
        vv = torch.randn(1, kvh, 512, d, device=p.device, dtype=p.dtype, generator=g)
        mask = torch.full((1, 1, 1, 512), torch.finfo(p.dtype).min, device=p.device, dtype=p.dtype)
        mask[..., :300] = 0
        ref, _ = sdpa_attention_forward(attn, qq, kk, vv, mask, scaling=attn.scaling)
        out, _ = _gqa1_attention(attn, qq, kk, vv, mask, scaling=attn.scaling)
        diff = float((out.float() - ref.float()).abs().max())
        if out.shape != ref.shape or diff > 1e-2:
            return warn(f"試しの計算が合わない（形 {tuple(out.shape)} / {tuple(ref.shape)}、最大差 {diff:.3g}）")
        ALL_ATTENTION_FUNCTIONS[GQA_ATTN] = _gqa1_attention
        cfg._attn_implementation = GQA_ATTN
        print(f"[attn] 1 位置の注意を repeat_kv なしで計算します（試しの計算の最大差 {diff:.3g}）", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        return warn(f"{type(e).__name__}: {e}")
