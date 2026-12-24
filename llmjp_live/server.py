"""実時間の対話サーバ。ブラウザ（kyutai moshi の Web UI）と話せる。

プロトコルは kyutai moshi と同じ WebSocket（/api/chat）: 0x00 握手 / 0x01 opus の声 / 0x02 文字。
一度に話せるのは 1 接続（後から来た接続は前の接続が終わるまで待つ）。

  python -m llmjp_live.server --hf-repo llm-jp/llm-jp-live-v1
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time

import numpy as np
import torch

from llmjp_live.audio import HOP, LOOK, set_reuse_cuda_stream
from llmjp_live.hub import HF_REPO, resolve_model_dir, resolve_web_ui
from llmjp_live.model import load, load_mimi
from llmjp_live.policy import FR_S, SamplePol
from llmjp_live.session import Session
from llmjp_live.stream import FastStream, log


def add_model_args(ap: argparse.ArgumentParser):
    ap.add_argument("--hf-repo", default=HF_REPO, help="重みを取得する Hugging Face Hub のリポジトリ")
    ap.add_argument("--model_dir", default=None, help="config.json と model.safetensors のある手元のフォルダ（指定すると --hf-repo は使わない）")


def add_generation_args(ap: argparse.ArgumentParser):
    """生成の設定。既定 = 公開の設定（動作確認・評価で使ったもの）。"""
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.7, help="話す文字の温度")
    ap.add_argument("--top_p", type=float, default=0.9, help="話す文字の top-p")
    ap.add_argument("--rep_window_s", type=float, default=3.0, help="repetition penalty を見る直近の秒数")
    ap.add_argument("--rep_penalty", type=float, default=1.3)
    ap.add_argument("--ngram_block", type=int, default=6, help="直近に出た n-gram の繰り返しを禁止する n")
    ap.add_argument("--ngram_window_s", type=float, default=30.0)
    ap.add_argument("--bc_max_tokens", type=int, default=1000000, help="ユーザーの番の中で話してよい文字のトークン数（既定 = 制限なし）")
    ap.add_argument("--bc_gap", type=int, default=2)
    ap.add_argument("--vad_floor", type=float, default=3e-3, help="有声の判定の RMS の下限")
    ap.add_argument("--max_frames", type=int, default=9000, help="これを超えたら文脈を作り直す（9000 = 12 分）")


EMBED_AUTO_GB = 30.0  # --embed-on-cpu auto: 使える GPU メモリがこれ未満なら embed_tokens を CPU に置く


def _limit_gib(v: str) -> float:
    x = float(v)
    if not x > 0:
        raise argparse.ArgumentTypeError(f"0 より大きい値を指定してください（{v}）")
    return x


def add_memory_args(ap: argparse.ArgumentParser):
    """GPU メモリ・速さの設定。どれも出力は変わらない。"""
    ap.add_argument("--embed-on-cpu", dest="embed_on_cpu", choices=["auto", "on", "off"], default="auto",
                    help="LLM の embed_tokens（1.6 GB）を CPU のメモリに置く。auto = 起動時に使える GPU メモリが "
                         f"{EMBED_AUTO_GB:g} GB 未満なら on（24 GB のカードなど）。on にすると GPU が 1.6 GB 減り、CPU 側が 1.6 GB 増える")
    ap.add_argument("--no-mimi-graph", dest="no_mimi_graph", action="store_true",
                    help="Mimi の復号を CUDA graph にしない。CUDA graph でエラーが出るときに使う（graph の方が 1 フレーム 3〜4 ms 速い）")
    ap.add_argument("--reuse-cuda-stream", dest="reuse_cuda_stream", choices=["on", "off"], default="on",
                    help="CUDA graph を撮るときの作業用の stream を 1 本だけ作って使い回す。off にすると接続のたびに新しく作るため、"
                         "GPU メモリが少しずつ（H200 で 1 接続 32 MiB、最大で約 0.5 GB）増える。どちらでも出力は変わらない")
    ap.add_argument("--gpu-mem-limit-gib", dest="gpu_mem_limit_gib", type=_limit_gib, default=None, metavar="GiB",
                    help="このプログラム（torch）が使ってよい GPU メモリの上限を GiB で決める。GPU を他のプログラムと分け合うときに使う。"
                         "--embed-on-cpu auto の判断にもこの値を使う（空きとこの値の小さい方）。"
                         "未指定なら上限なし。0 以下はエラー。カードの容量以上を指定したときは警告を出して上限なしで動く")


def setup_memory(a, device) -> bool:
    """add_memory_args の設定を当てる（モデルを読み込む前に呼ぶ）。戻り値 = embed_tokens を CPU に置くか。"""
    set_reuse_cuda_stream(a.reuse_cuda_stream == "on")
    log(f"作業用の CUDA stream の使い回し: {a.reuse_cuda_stream}")
    if a.no_mimi_graph:
        os.environ["NO_CUDA_GRAPH"] = "1"
    ng = os.environ.get("NO_CUDA_GRAPH", "")
    log(f"Mimi の復号の CUDA graph: {'off' if ng.lower() not in ('0', 'no', 'n', '') else 'on'}（NO_CUDA_GRAPH={ng!r}）")
    free, total = torch.cuda.mem_get_info(device)
    avail = free
    lim = a.gpu_mem_limit_gib
    if lim is None:
        log(f"GPU メモリの上限: なし（カードの容量 {total / 2**30:.1f} GiB、いまの空き {free / 2**30:.1f} GiB）")
    elif lim * 2**30 >= total:
        log(f"WARNING GPU メモリの上限 {lim:g} GiB はカードの容量 {total / 2**30:.1f} GiB 以上なので、上限なしで動きます")
    else:
        torch.cuda.set_per_process_memory_fraction(lim * 2**30 / total, device)
        avail = min(free, int(lim * 2**30))
        log(f"GPU メモリの上限: {lim:g} GiB（カードの容量 {total / 2**30:.1f} GiB、いまの空き {free / 2**30:.1f} GiB）")
    on = a.embed_on_cpu == "on" or (a.embed_on_cpu == "auto" and avail < EMBED_AUTO_GB * 1e9)
    why = f"使える GPU メモリ {avail / 1e9:.1f} GB {'<' if avail < EMBED_AUTO_GB * 1e9 else '≥'} {EMBED_AUTO_GB:g} GB"
    log(f"embed_tokens: {'CPU' if on else 'GPU'}（--embed-on-cpu {a.embed_on_cpu}; {why}）")
    return on


def policy_factory(a, device):
    kw = dict(temp=a.temp, top_p=a.top_p, rep_window_s=a.rep_window_s, rep_penalty=a.rep_penalty, ngram_block=a.ngram_block,
              ngram_window_s=a.ngram_window_s, bc_max_tokens=a.bc_max_tokens, bc_gap=a.bc_gap)
    return lambda: SamplePol(seed=a.seed, device=device, **kw)


class Server:
    def __init__(self, a):
        torch.set_grad_enabled(False)
        self.a = a
        self.dev = torch.device("cuda", 0)
        emb_cpu = setup_memory(a, self.dev)
        self.m, self.tok, self.cfg = load(a.model_dir, device="cuda:0", embed_on_cpu=emb_cpu)
        self.mimi = load_mimi(self.cfg, device="cuda:0")
        self.fast = FastStream(self.m, a.max_frames + 2, seed=a.seed)
        self.policy_fn = policy_factory(a, self.dev)
        self.lock = asyncio.Lock()
        log(f"loaded {a.model_dir}")

    def session(self):
        return Session(self.m, self.tok, self.mimi, self.fast, self.policy_fn, seed=self.a.seed, vad_floor=self.a.vad_floor,
                       max_frames=self.a.max_frames)

    def warmup(self):
        s = self.session()
        s.push16(np.random.default_rng(0).standard_normal(HOP * 400 + LOOK).astype(np.float32) * 0.01)  # 30 秒の切れ目をまたぐ
        while s.ready():
            s.step()
        torch.cuda.synchronize()
        log(f"warmup done ({len(s.lat)} frames, last {s.lat[-1]:.1f} ms)")

    async def handle_chat(self, request):
        import aiohttp
        import sphn
        from aiohttp import web

        ws = web.WebSocketResponse()
        await ws.prepare(request)
        close = False

        async def recv_loop():
            nonlocal close
            try:
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.ERROR:
                        log(f"error {ws.exception()}")
                        break
                    elif message.type == aiohttp.WSMsgType.CLOSED:
                        break
                    elif message.type != aiohttp.WSMsgType.BINARY:
                        continue
                    data = message.data
                    if isinstance(data, bytes) and len(data) > 0 and data[0] == 1:
                        opus_reader.append_bytes(data[1:])
            finally:
                close = True
                log("connection closed")

        async def opus_loop():
            last_log, last_warn, t_first, n24 = time.time(), 0.0, None, 0

            def drain():
                nonlocal t_first, n24
                while True:
                    pcm = opus_reader.read_pcm()
                    if pcm.shape[-1] == 0:
                        return
                    if t_first is None:
                        t_first = time.time() - pcm.shape[-1] / 24000
                    n24 += pcm.shape[-1]
                    sess.push24(pcm)

            while not close:
                await asyncio.sleep(0.001)
                drain()
                while sess.ready() and not close:
                    _tok_id, text, out = sess.step()
                    if out is not None:
                        opus_writer.append_pcm(out)
                    drain()
                    lag = time.time() - (t_first + sess.enc.t * FR_S) if t_first is not None else 0.0
                    if lag > 0.3 and time.time() - last_warn > 5:
                        log(f"WARNING lag {lag:.2f}s at frame {sess.enc.t}")
                        last_warn = time.time()
                    if text:
                        await ws.send_bytes(b"\x02" + text.encode("utf-8"))
                    if time.time() - last_log > 10:
                        lat = np.array(sess.lat[-125:])
                        log(f"frame {sess.enc.t}: ms p50 {np.median(lat):.1f} p90 {np.percentile(lat, 90):.1f} max {lat.max():.1f} | lag {lag:.2f}s")
                        last_log = time.time()
                    await asyncio.sleep(0)

        async def send_loop():
            while not close:
                await asyncio.sleep(0.001)
                b = opus_writer.read_bytes()
                if len(b) > 0:
                    await ws.send_bytes(b"\x01" + b)

        log("accepted connection")
        async with self.lock:
            opus_writer = sphn.OpusStreamWriter(24000)
            opus_reader = sphn.OpusStreamReader(24000)
            sess = self.session()
            await ws.send_bytes(b"\x00")
            await asyncio.gather(opus_loop(), recv_loop(), send_loop())
            if sess.lat:
                L = np.array(sess.lat)
                log(f"session {len(L)} frames: ms p50 {np.median(L):.1f} p90 {np.percentile(L, 90):.1f} p99 {np.percentile(L, 99):.1f}")
        log("done with connection")
        return ws


def main():
    from aiohttp import web

    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--static", default=None, help="kyutai moshi の Web UI のフォルダ（既定 = kyutai/moshi-artifacts から取得）")
    ap.add_argument("--host", default="127.0.0.1", help="接続を受けるアドレス（既定 = このマシンからだけ。認証はないので外に開くときは注意）")
    ap.add_argument("--port", type=int, default=8998)
    add_generation_args(ap)
    add_memory_args(ap)
    a = ap.parse_args()
    a.model_dir, a.static = resolve_model_dir(a.model_dir, a.hf_repo), resolve_web_ui(a.static)
    srv = Server(a)
    srv.warmup()
    app = web.Application()
    app.router.add_get("/api/chat", srv.handle_chat)

    async def handle_root(_):
        return web.FileResponse(os.path.join(a.static, "index.html"))

    app.router.add_get("/", handle_root)
    app.router.add_static("/", path=a.static, follow_symlinks=True, name="static")
    log(f"Access the Web UI at http://{a.host}:{a.port}")
    web.run_app(app, port=a.port, host=a.host)


if __name__ == "__main__":
    with torch.no_grad():
        main()
