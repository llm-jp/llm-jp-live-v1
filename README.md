# LLM-jp-Live-v1: Japanese Full-duplex Spoken Dialogue Model

[![English](https://img.shields.io/badge/README-English-red.svg)](README-en.md) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[🤗 **Model**](https://huggingface.co/llm-jp/llm-jp-live-v1)
&nbsp;|&nbsp;
[💻 **Code**](https://github.com/llm-jp/llm-jp-live-v1)
&nbsp;|&nbsp;
[🎧 **Demo**](https://llm-jp.github.io/llm-jp-live-v1/)

LLM-jp-Live-v1は，日本語のfull-duplex（同時双方向）音声対話モデルです．日本語の大規模言語モデル [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct) を土台とし，ユーザの音声を80ミリ秒ごとに聞きながら，同時にシステムのテキストと音声を80ミリ秒ごとに生成します．発話の区切りを外部から与える必要はなく，相づち，割り込まれたときに話すのを止めること，相手が黙ったときに話し直すことを，1つのモデルで行います．

このリポジトリには，LLM-jp-Live-v1の推論コードが含まれています．

> [!NOTE]
> 本モデルは試作段階であり，応答が不自然な場合や，事実と異なる内容を話す場合があります．


## Models

### LLM-jp-Live-v1
- **🤗 Model:** [llm-jp/llm-jp-live-v1](https://huggingface.co/llm-jp/llm-jp-live-v1)
- **土台のモデル:** [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct)
- **学習データ:** ReazonSpeech，LLM-jp-Zoom1，合成対話（LLM-jpで独自に構築）

モデルのリポジトリには，以下のファイルが含まれています:
- `model.safetensors` - 学習した部分の重み（約9.6億パラメータ，BF16，約1.9 GB）
- `config.json` - モデルの構成，実行時に取得する部品の版，生成の既定値

LLM-jp-Live-v1は，次の3つからなります．

- **音声エンコーダ**: [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3)のエンコーダ
- **LLM**: [LLM-jp-4-8B-Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct)にLoRAを加えたもの
- **音声デコーダ**: [Moshi](https://huggingface.co/kyutai/moshiko-pytorch-bf16)のDepth Transformerと，音声コーデックMimi

Whisper large-v3，LLM-jp-4-8B-Instruct，Mimiは重みを変更せずに使っているため，モデルのリポジトリには含めていません．初回の実行時に，推論コードが各リポジトリから自動で取得します．

評価結果は下の[Evaluation](#evaluation)と[EVALUATION.md](EVALUATION.md)を，モデルの構造と制限事項は[モデルカード](https://huggingface.co/llm-jp/llm-jp-live-v1)を参照してください．


## Interactive Demo

LLM-jp-Live-v1と対話する方法を説明します．本モデルは構成がMoshiと異なるため，`moshi.server`では動作しません．このリポジトリの推論コードを使用してください．

### Installation

次の環境が必要です．

- Linux
- メモリ24 GB以上のNVIDIA GPU（NVIDIA H200とNVIDIA RTX A5000（24 GB）で動作を確認）
- Python 3.12

```bash
git clone https://github.com/llm-jp/llm-jp-live-v1.git
cd llm-jp-live-v1
pip install -e .
```

### Usage

次のコマンドで，対話用のweb UIを起動できます．重みとweb UIは初回に自動で取得します．

```bash
python -m llmjp_live.server --hf-repo llm-jp/llm-jp-live-v1
```

起動後，ブラウザで `http://localhost:8998` を開き，マイクを許可して話しかけてください．一度に対話できるのは1人です．
サーバは，動かしているマシンからの接続だけを受け付けます．別のマシンのブラウザから使う場合は，SSHのポート転送（`ssh -L 8998:localhost:8998 <サーバ>`）を使ってください．

録音した音声で試すこともできます．

```bash
python -m llmjp_live.offline --hf-repo llm-jp/llm-jp-live-v1 --input user.wav --output out.wav
```

`out.wav` はステレオ（左がユーザ，右がシステム）です．`out.txt` にはシステムのテキストが入ります．

### Tips

- GPUメモリは，H200では約21.9 GiB使用します．
- `--embed-on-cpu {auto,on,off}`（既定 `auto`）：GPUのメモリが少ないときは，LLMの入力の埋め込みをCPUのメモリに置きます．GPUメモリが1.6 GB減り，CPU側のメモリが1.6 GB増えます．`auto` は，使えるGPUメモリが30 GB未満のときにこれを選びます．
- 初回は，取得する部品のために約23 GBのディスク容量が必要です．
- モデルの発話音声がエコーすることを避けるため，対話時にはスピーカではなくイヤホン・ヘッドホンを使用してください．
- 対話が12分を超えると，それまでの文脈を消して続けます．
- 生成の既定値は，テキストが温度0.7・top-p 0.9，音声が温度0.8・top-k 250です．テキストの値は `python -m llmjp_live.server --help` で確認・変更できます．音声の値は固定です．


## Training Details

<table>
<thead><tr><th>段</th><th>目的</th><th>データ</th><th>量</th></tr></thead>
<tbody>
<tr><td align="center" rowspan="3">1</td><td rowspan="3">音声の入力をLLMにつなぎ，音声で聞いた指示・質問に答える</td><td><a href="https://research.reazon.jp/projects/ReazonSpeech/">ReazonSpeech</a></td><td align="right" nowrap>5,000時間</td></tr>
<tr></tr>
<tr><td>合成音声の指示・質問応答</td><td align="right" nowrap>4,040時間</td></tr>
<tr></tr>
<tr><td align="center">2</td><td>複数ターンの対話を学び，応答の文字を80ミリ秒ごとの時間軸に並べて音声を生成する</td><td>合成音声の複数ターン対話</td><td align="right" nowrap>約320万対話</td></tr>
<tr></tr>
<tr><td align="center" rowspan="5">3</td><td rowspan="5">重なり・割り込み・相づちを含むfull-duplex対話を学び，システムの声を1話者にそろえる</td><td>多話者の合成full-duplex対話</td><td align="right" nowrap>8,770時間</td></tr>
<tr></tr>
<tr><td>システム側が1話者の合成full-duplex対話</td><td align="right" nowrap>5,378時間</td></tr>
<tr></tr>
<tr><td>LLM-jp-Zoom1</td><td align="right" nowrap>167時間</td></tr>
<tr></tr>
<tr><td align="center">4</td><td>話すタイミングの強化学習</td><td>段3のデータから切り出した場面</td><td align="right" nowrap>約30.6万場面</td></tr>
</tbody>
</table>

合成対話の音声の一部は，LLM-jp-Zoom1で追加学習した音声合成モデル（FireRedTTS-2）で生成しています．システムの声は，声変換（RVC）で架空の1話者の声に変換しています．LLM-jp-Zoom1の対話も，システム側の話者の声を同じ方法で変換して使っています．学習の手順と合成対話の作り方は[モデルカード](https://huggingface.co/llm-jp/llm-jp-live-v1)を参照してください．


## Evaluation

日本語で話せるfull-duplex音声対話モデルと比べました（2026年12月測定）．研究会（SLUD 第108回）での発表の後にモデルを一部変更し，公開モデルを用いて改めて評価しました．このため，発表論文に記載されている評価結果とは一部異なります．ここには要約だけを載せます．測り方，Haruの設定，すべての値は [EVALUATION.md](EVALUATION.md) を参照してください．Haru 122Bは，公開元がプレビュー版として公開しているモデル（[Haru-122B-A10B-Preview](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview)）です．

### 人による一対比較（Arena）

[Spoken Dialogue Arena](https://doi.org/10.11517/jsaislud.108.0_305) で，評価者が名前を伏せた2つのモデルと順にブラウザで声で1〜2分会話し，どちらが良かったかを投票した結果です．項目ごとの評点は5段階です．勝率は引き分けを除いた値です．

![Arenaの投票結果．引き分けを除いたLLM-jp-Live-v1の勝率は，Haru 122Bに39%，Haru 4Bに68%，LLM-jp-Moshi v1.1-baseに70%，J-Moshi-extに81%，LLM-jp-Moshi v1に100%](figures/arena_votes_ja.png)

項目ごとの評点の平均です（5段階）．LLM-jp-Live-v1の値は，5つの組み合わせすべての平均です．

![Arenaの項目ごとの評点．LLM-jp-Live-v1はタイミング・話し方・応答内容で最も高く，音声の品質はHaru 122BとHaru 4Bが高い．話し方はHaru 122Bとほぼ同じ](figures/arena_scores_ja.png)

音声の品質は，Haru 122BとHaru 4Bのほうが高い評価でした．

### 日本語ベンチマーク

質問を音声で聞かせ，応答を言語モデル（Gemma 4 31B）が採点しました．5回生成した平均で，いずれも高いほど良い値です．Haruには「質問に正確に答えるアシスタント」という人物設定を与えました．

![日本語ベンチマークの結果．LLM-jp-Live-v1はJaQuAD 0.57，ELYZA 2.56，Spoken-ELYZA 2.23，MT-Bench 1ターン目 4.04・2ターン目 3.59で，どれも比べたモデルの中で最も高い](figures/bench_ja.png)

### 話すタイミング（Full-Duplex-Bench-JA）

[Full-Duplex-Bench-JA](https://github.com/llm-jp/full-duplex-bench-ja) の3つの場面（LLM-jp-Zoom1の実際の会話から作成）で，モデルが自分の番として話し始めた割合（TOR）です．短い相づちは数えません．場面の数は，言いよどみ202，相づち191，話者交替163です．相づちは参考値です．

![話し始めた割合（TOR）．LLM-jp-Live-v1は言いよどみ0.09，相づち0.35，話者交替0.50](figures/timing_ja.png)

### 割り込み

モデルが話している途中でユーザが口をはさんだときの結果です．時間は中央値です．詳細は [EVALUATION.md](EVALUATION.md#32-割り込み) を参照してください．

![割り込みの結果．LLM-jp-Live-v1は止まるまで0.74秒，次に話し始めるまで0.42秒，返事の関連度4.19](figures/interrupt_ja.png)

### 結果を読むときの注意

- 日本語ベンチマークの応答の内容と割り込みの関連度は，言語モデル（Gemma 4 31B）による自動採点です．
- JaQuAD・MT-Benchの質問と割り込みのユーザの声は，CosyVoice2で合成した音声です（声はJVSコーパスの話者）．ELYZA・Spoken-ELYZAはVoiceBench-jaの音声です．
- 時間はモデル単体の計算によるもので，マイク・通信・再生の遅れを含みません．


## Terms of Use

LLM-jp-Live-v1は [Apache License, Version 2.0](LICENSE) の下で公開されています．ただし，重みにはKyutaiのMoshi（[kyutai/moshiko-pytorch-bf16](https://huggingface.co/kyutai/moshiko-pytorch-bf16)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）を初期値として追加学習した部分が含まれます．第三者の著作物の表示は [NOTICE](NOTICE) を参照してください．
本モデルは，なりすましや詐欺などの悪意ある目的での使用を意図したものではありません．また，本モデルの出力には，学習データに起因するバイアス，不正確な情報，または不適切もしくは攻撃的な内容が含まれる可能性があります．
我々はその使用によって生じるいかなる損害についても責任を負いません．


## Acknowledgments

本研究では，国立研究開発法人産業技術総合研究所および株式会社AIST Solutionsが提供するAI橋渡しクラウド（ABCI）3.0を，「ABCI 3.0開発加速利用」の支援を受けて実施しました．


## Citation

LLM-jp-Live-v1を使用する場合は，以下を引用してください．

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

本モデルが使用しているMoshiの文献は次のとおりです．

```bibtex
@article{defossez2024moshi,
    title={Moshi: a speech-text foundation model for real-time dialogue},
    author={D{\'e}fossez, Alexandre and Mazar{\'e}, Laurent and Orsini, Manu and Royer, Am{\'e}lie and P{\'e}rez, Patrick and J{\'e}gou, Herv{\'e} and Grave, Edouard and Zeghidour, Neil},
    journal={arXiv preprint arXiv:2410.00037},
    year={2024}
}
```

評価に用いたSpoken Dialogue Arenaの文献は次のとおりです．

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
