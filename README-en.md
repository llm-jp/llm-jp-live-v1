# LLM-jp-Live-v1: Japanese Full-duplex Spoken Dialogue Model

[![Japanese](https://img.shields.io/badge/README-日本語-red.svg)](README.md) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[🤗 **Model**](https://huggingface.co/llm-jp/llm-jp-live-v1)
&nbsp;|&nbsp;
[💻 **Code**](https://github.com/llm-jp/llm-jp-live-v1)
&nbsp;|&nbsp;
[🎧 **Demo**](https://llm-jp.github.io/llm-jp-live-v1/)

LLM-jp-Live-v1 is a full-duplex spoken dialogue model for Japanese. It is built on the Japanese large language model [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct). While listening to the user's speech in 80 ms steps, it generates the system's text and speech at the same time, also in 80 ms steps. No external turn segmentation is needed: a single model handles backchannels, stopping when interrupted, and resuming when the user falls silent.

This repository contains the inference code for LLM-jp-Live-v1.

> [!NOTE]
> This model is a prototype. Its responses may be unnatural or factually incorrect.


## Models

### LLM-jp-Live-v1
- **🤗 Model:** [llm-jp/llm-jp-live-v1](https://huggingface.co/llm-jp/llm-jp-live-v1)
- **Base model:** [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct)
- **Training data:** ReazonSpeech, LLM-jp-Zoom1, and synthetic dialogues built in-house by LLM-jp

The model repository contains the following files:
- `model.safetensors` - weights of the trained parts (about 0.96B parameters, BF16, about 1.9 GB)
- `config.json` - model configuration, pinned revisions of the components fetched at run time, and generation defaults

LLM-jp-Live-v1 consists of three parts:

- **Speech encoder**: the encoder of [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3)
- **LLM**: [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct) with LoRA
- **Speech decoder**: the Depth Transformer of [Moshi](https://huggingface.co/kyutai/moshiko-pytorch-bf16) and the Mimi audio codec

Whisper large-v3, LLM-jp-4-8B-Instruct and Mimi are used with their original weights and are not included in the model repository. The inference code downloads them on the first run.

See [Evaluation](#evaluation) below and [EVALUATION.md](EVALUATION.md) for evaluation results, and the [model card](https://huggingface.co/llm-jp/llm-jp-live-v1) for the model structure and limitations.


## Interactive Demo

LLM-jp-Live-v1 differs in structure from Moshi and does not run on `moshi.server`. Please use the inference code in this repository.

### Installation

Requirements:

- Linux
- An NVIDIA GPU with 24 GB or more of memory (verified on NVIDIA H200 and NVIDIA RTX A5000 (24 GB))
- Python 3.12

```bash
git clone https://github.com/llm-jp/llm-jp-live-v1.git
cd llm-jp-live-v1
pip install -e .
```

### Usage

The following command starts a web UI for dialogue. The weights and the web UI are downloaded automatically on the first run.

```bash
python -m llmjp_live.server --hf-repo llm-jp/llm-jp-live-v1
```

Open `http://localhost:8998` in a browser, allow microphone access, and start talking. The server handles one conversation at a time.
The server accepts connections only from the machine it runs on. To use a browser on another machine, use SSH port forwarding (`ssh -L 8998:localhost:8998 <server>`).

You can also run the model on recorded speech.

```bash
python -m llmjp_live.offline --hf-repo llm-jp/llm-jp-live-v1 --input user.wav --output out.wav
```

`out.wav` is stereo (left: user, right: system). `out.txt` contains the system's text.

### Tips

- About 21.9 GiB of GPU memory is used on an H200.
- `--embed-on-cpu {auto,on,off}` (default `auto`): when GPU memory is short, keeps the LLM input embedding table in CPU memory. GPU memory drops by 1.6 GB and CPU memory grows by 1.6 GB. `auto` selects this when less than 30 GB of GPU memory is available.
- The first run needs about 23 GB of disk space for the downloaded components.
- To prevent echo of the model's speech output, please use earphones or headphones instead of speakers.
- When a dialogue exceeds 12 minutes, the model continues after clearing the earlier context.
- Generation defaults are temperature 0.7 and top-p 0.9 for text, and temperature 0.8 and top-k 250 for speech. The text settings can be listed and changed with `python -m llmjp_live.server --help`; the speech settings are fixed.


## Training Details

<table>
<thead><tr><th>Stage</th><th>Purpose</th><th>Data</th><th>Amount</th></tr></thead>
<tbody>
<tr><td align="center" rowspan="3">1</td><td rowspan="3">Connect speech input to the LLM and answer spoken instructions and questions</td><td><a href="https://research.reazon.jp/projects/ReazonSpeech/">ReazonSpeech</a></td><td align="right" nowrap>5,000 hours</td></tr>
<tr></tr>
<tr><td>Synthetic spoken instructions and QA</td><td align="right" nowrap>4,040 hours</td></tr>
<tr></tr>
<tr><td align="center">2</td><td>Learn multi-turn dialogue, align response text to an 80 ms time axis, and generate speech</td><td>Synthetic multi-turn dialogues</td><td align="right" nowrap>approx. 3.2M dialogues</td></tr>
<tr></tr>
<tr><td align="center" rowspan="5">3</td><td rowspan="5">Learn full-duplex dialogue with overlaps, interruptions and backchannels, and unify the system voice to a single speaker</td><td>Synthetic multi-speaker full-duplex dialogues</td><td align="right" nowrap>8,770 hours</td></tr>
<tr></tr>
<tr><td>Synthetic full-duplex dialogues with a single system speaker</td><td align="right" nowrap>5,378 hours</td></tr>
<tr></tr>
<tr><td>LLM-jp-Zoom1</td><td align="right" nowrap>167 hours</td></tr>
<tr></tr>
<tr><td align="center">4</td><td>Reinforcement learning on speaking timing</td><td>Scenes cut from the stage 3 data</td><td align="right" nowrap>approx. 306,000 scenes</td></tr>
</tbody>
</table>

Part of the speech in the synthetic dialogues was generated with a text-to-speech model (FireRedTTS-2) fine-tuned on LLM-jp-Zoom1. The system voice was converted to the voice of a single fictional speaker with voice conversion (RVC). In the LLM-jp-Zoom1 dialogues, the voice of the system-side speaker was converted in the same way. See the [model card](https://huggingface.co/llm-jp/llm-jp-live-v1) for the training procedure and how the synthetic dialogues were built.


## Evaluation

We compared LLM-jp-Live-v1 with full-duplex spoken dialogue models that speak Japanese (measured in December 2026). After the presentation at the workshop (SLUD, 108th meeting), the model was partly changed and re-evaluated using the released model. The results therefore differ in part from those reported in the workshop paper. Only a summary is given here. See [EVALUATION.md](EVALUATION.md) (in Japanese) for the methods, the settings used for Haru and all results. Haru 122B is a model released by its developer as a preview version ([Haru-122B-A10B-Preview](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview)).

### Human pairwise comparison (Arena)

Results from [Spoken Dialogue Arena](https://doi.org/10.11517/jsaislud.108.0_305): raters talked by voice in the browser with two anonymized models in turn for 1–2 minutes each and voted for the better one. Per-item scores are on a 5-point scale. Win rates exclude ties.

![Arena votes. Win rates of LLM-jp-Live-v1 excluding ties: 39% against Haru 122B, 68% against Haru 4B, 70% against LLM-jp-Moshi v1.1-base, 81% against J-Moshi-ext and 100% against LLM-jp-Moshi v1](figures/arena_votes_en.png)

Average scores for each aspect (1–5). The values for LLM-jp-Live-v1 are averages over all five pairings.

![Arena scores by aspect. LLM-jp-Live-v1 scored highest on timing, speaking style and content; Haru 122B and Haru 4B scored higher on voice quality; on speaking style Haru 122B was almost the same](figures/arena_scores_en.png)

Haru 122B and Haru 4B were rated higher on voice quality.

### Japanese benchmarks

Questions were given as speech, and the responses were scored by a language model (Gemma 4 31B). Values are averages over 5 generations; higher is better. Haru was given a persona prompt describing an assistant that answers questions accurately.

![Japanese benchmark results. LLM-jp-Live-v1 scored 0.57 on JaQuAD, 2.56 on ELYZA, 2.23 on Spoken-ELYZA, and 4.04 and 3.59 on MT-Bench turns 1 and 2, the highest of the compared models on each](figures/bench_en.png)

### Speaking timing (Full-Duplex-Bench-JA)

The rate at which the model started its own turn (TOR) in three scene types of [Full-Duplex-Bench-JA](https://github.com/llm-jp/full-duplex-bench-ja), built from real LLM-jp-Zoom1 conversations. Short backchannels are not counted. There are 202 pause, 191 backchannel and 163 turn-taking scenes; backchannel values are for reference.

![Takeover rate (TOR). LLM-jp-Live-v1: pause 0.09, backchannel 0.35, turn-taking 0.50](figures/timing_en.png)

### User interruptions

Results when the user cuts in while the model is speaking. Times are medians. See [EVALUATION.md](EVALUATION.md#32-割り込み) (in Japanese) for details.

![Interruption results. LLM-jp-Live-v1: 0.74 s to stop, 0.42 s to the next utterance, relevance 4.19](figures/interrupt_en.png)

### Notes

- Response content in the Japanese benchmarks and relevance in the interruption test were scored automatically by a language model (Gemma 4 31B).
- The user speech for the JaQuAD and MT-Bench questions and for the interruption test was synthesized with CosyVoice2 (voices of JVS corpus speakers). ELYZA and Spoken-ELYZA use the VoiceBench-ja audio.
- Times are model computation only and do not include microphone, network or playback delays.


## Terms of Use

LLM-jp-Live-v1 is released under the [Apache License, Version 2.0](LICENSE). The weights include parts initialized from Kyutai's Moshi ([kyutai/moshiko-pytorch-bf16](https://huggingface.co/kyutai/moshiko-pytorch-bf16), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and further trained by us. See [NOTICE](NOTICE) for third-party attributions.
This model is not intended for use in malicious activities, including but not limited to impersonation or fraud. The outputs generated by this model may contain biases, inaccuracies, or inappropriate or offensive content originating from the training data.
We assume no responsibility for any damages arising from its use.


## Acknowledgments

We used ABCI 3.0 provided by AIST and AIST Solutions with support from “ABCI 3.0 Development Acceleration Use”.


## Citation

If you use LLM-jp-Live-v1, please cite the following.

```bibtex
@inproceedings{kojima2026fullduplex,
    title={日本語大規模言語モデルを起点とした全二重音声対話モデルの構築と学習方法の検討},
    author={小島啓吾 and 藤江真也 and 高道慎之介 and 小川哲司 and 東中竜一郎},
    booktitle={人工知能学会 言語・音声理解と対話処理研究会（SLUD）第108回研究会},
    pages={244--249},
    year={2026},
    month={Nov},
    doi={10.11517/jsaislud.108.0_244}
}
```

The reference for Moshi, which this model builds on, is as follows.

```bibtex
@article{defossez2024moshi,
    title={Moshi: a speech-text foundation model for real-time dialogue},
    author={D{\'e}fossez, Alexandre and Mazar{\'e}, Laurent and Orsini, Manu and Royer, Am{\'e}lie and P{\'e}rez, Patrick and J{\'e}gou, Herv{\'e} and Grave, Edouard and Zeghidour, Neil},
    journal={arXiv preprint arXiv:2410.00037},
    year={2024}
}
```

The Spoken Dialogue Arena used for the evaluation:

```bibtex
@inproceedings{abe2026arena,
    title={Spoken Dialogue Arena：全二重音声対話システムのライブA/B評価プラットフォーム},
    author={阿部雄斗 and 佐伯真於 and 藤江真也 and 高道慎之介 and 小川哲司 and 東中竜一郎},
    booktitle={人工知能学会 言語・音声理解と対話処理研究会（SLUD）第108回研究会},
    pages={305--310},
    year={2026},
    month={Nov},
    doi={10.11517/jsaislud.108.0_305}
}
```
