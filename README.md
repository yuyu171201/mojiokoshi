# mojiokoshi — 外部に送らないローカルAI文字起こし

講義・会議・インタビュー・動画の録音を、**Mac の中だけで**文字起こしするコマンドラインツールです。読みやすい Markdown と、動画用の字幕ファイル（SRT / WebVTT）を出力します。

- **外部送信なし・API費用なし**：音声は Apple Silicon 上の Whisper（mlx-whisper）で処理し、クラウドには送りません。社外秘の会議や取材音声も扱えます。
- **速い**：1分の会議音声を約6秒で処理（Apple M5 / 16GB、whisper-large-v3-turbo、実時間の約10倍速）。3時間の講義も1コマンドで処理できます。
- **読める形で出す**：「えーと」「あのー」などのフィラー除去、5分ごとの見出し、段落整形。検証用に除去前の全文も残します。
- **Whisper特有の誤りを抑える**：無音区間での幻覚（「ご視聴ありがとうございました」など）や同じ文の繰り返しを、設定と後処理の両方で除去します。
- **専門用語に強くする**：スライドPDFや資料を渡すと、頻出する専門用語を抽出して認識のヒントにします。
- **聞き直すべき場所を一覧にする**（`--review`）：表記揺れ（ルール）と聞き間違いの疑い（LM Studio 上のローカルLLM、既定 Qwen3 14B）を、**語単位の時刻・【】付きの本文**で「要確認リスト」にします。本文は書き換えません。ここも外部送信なしです。

## デモ

[`examples/demo_script.txt`](examples/demo_script.txt) の架空の会議（約1分、macOS の合成音声2人）を処理した結果です。

```bash
./examples/make_demo.sh                       # 合成音声で src/demo_meeting.m4a を作る
uv run transcribe.py demo_meeting --review --format md,srt,vtt --out examples/output
```

| ファイル | 内容 |
|---|---|
| [`demo_meeting.md`](examples/output/demo_meeting.md) | フィラー除去・段落整形済みの本文 |
| [`demo_meeting_raw.md`](examples/output/demo_meeting_raw.md) | 除去前の全文（タイムスタンプ付き） |
| [`demo_meeting.srt`](examples/output/demo_meeting.srt) / [`.vtt`](examples/output/demo_meeting.vtt) | 動画用字幕（1枚32字以内、句読点で分割） |
| [`demo_meeting_review.md`](examples/output/demo_meeting_review.md) | 要確認リスト（表記揺れ・聞き間違いの疑い・数字の食い違い） |

**フィラー除去の例**

```
raw:   [00:00:00] えーと、それでは定例会議を始めます。
       [00:00:46] うーん。イベントは、参加者がまだ20名ほどなので、…
整形後: それでは定例会議を始めます。… イベントは、参加者がまだ20名ほどなので、…
```

**AIだけでは残る誤り**：このデモでは「デモ→でも」「十五日→11日」などを誤認識しています（合成音声のため実音声より不利な条件です）。そこで次の3段階で仕上げます。

## 3段階の仕上げ（Whisper → 要確認リスト → 人）

| 段階 | 担当 | やること |
|---|---|---|
| 1 | Whisper | 文字起こし。幻覚・繰り返し・フィラーを機械的に除去 |
| 2 | ルール＋ローカルLLM（`--review`） | 聞き直すべき場所を一覧にする。**本文は書き換えない** |
| 3 | 人 | 要確認リストの時刻の音声を聞いて直す。リストにない箇所も `_raw.md` と突き合わせる |

**要確認リストの例**（[`demo_meeting_review.md`](examples/output/demo_meeting_review.md)）

| 時刻 | 種類 | 該当箇所 | 本文 | 候補 | 備考 |
|---|---|---|---|---|---|
| 00:00:39.7 | 数字の食い違い? | 15日 | …予約システムは来月【15日】から導入する方向で… | 11日 | [00:00:30]で来月の11日から運用できる見込みと述べており…食い違い |

- **時刻は語単位**：Whisper の単語ごとの時刻を使うので、行の先頭（00:00:36）ではなく「15日」と言った位置に直接飛べる
- **種類は3つ**：`表記揺れ`（ルール。例: リンゴ×16／りんご×2）、`聞き間違い?`（LLM）、`数字の食い違い?`（LLM）
- **候補は推測**：正解とは限らない。人は「場所」を手がかりに音声を聞いて判断する

### なぜLLMに直させないのか（検証結果）

最初はLLMに本文を自動修正させる設計にしたが、検証で次のことが分かったため「場所を指すだけ」に変えた。

- **数字の食い違いは見つけるが、どちらが正しいかは分からない**：デモでは正しい「15日」を誤った「11日」に揃えようとした。LLMは音声を聞けない。
- **正しい語を壊すことがある**：実際の3時間の講義では、自動修正34件のうち「クエリティ→キーボード」（正: QWERTY）、「テンキー→キーボード」など、正しい語や別の誤りへの書き換えが混ざった。
- **一方で、場所の指摘としては役に立つ**：同じ講義で、長和平均（調和平均）、ウキペーティア（ウィキペディア）、ブードル（Moodle）、正々愛（生成AI）などの聞き間違いの場所を拾った。候補が外れていても（クエリティ→キーボード）、そこが誤認識であること自体は正しかった。
- **ノイズは機械的に捨てる**：LLMの指摘のうち、表記だけの違い・語や読点の付け足し・助詞の入れ替え・言い回しの好み・重複を除外する。講義では146件 → 64件に減った（別に表記揺れ4件）。助詞レベルの誤認識（相場れ→相場を）は取りこぼす。
- **文として成り立ってしまう聞き間違いは見逃す**：「先週でも見てきました」（正: デモを）は Qwen3 14B でも検出できなかった。
- 4B級の小さいモデル（Gemma 4 E4B）は、本物の誤りを見つけずに根拠のない書き換え（「20名→30名」）を提案したため不採用。

つまりLLMは「直す係」ではなく、**人が聞き直すべき場所を指す係**です。最終品質は人の確認で担保します。

## セットアップ（Apple Silicon Mac）

```bash
brew install ffmpeg uv
```

Python と依存関係（mlx-whisper, pypdf）は `uv run` が初回に自動で用意します（`transcribe.py` 冒頭のインラインメタデータ、`requirements.txt` と同内容）。初回はモデルのダウンロードがあります。

## 使い方

1. 音声・動画（.qta / .m4a / .mp3 / .wav / .mp4 / .mov など）を `src/` に置く
2. 実行する

```bash
uv run transcribe.py lecture                       # src/lecture.*（拡張子は省略可）
uv run transcribe.py                               # src/内のファイルを番号で選択
uv run transcribe.py a b c                         # 複数ファイルを順に処理
uv run transcribe.py --all                         # src/内をすべて処理
uv run transcribe.py meeting --format md,srt,vtt   # 字幕も出力
uv run transcribe.py lecture --prompt terms.txt    # 専門用語を渡す
```

3. `out/` に成果物が出力される

| オプション | 内容 |
|---|---|
| `--format md,srt,vtt` | 出力形式（カンマ区切り、既定 `md`） |
| `--all` | `src/` 内をすべて処理 |
| `--model MODEL` | プリセット `turbo`（既定）/ `large-v3` / `kotoba`、HFリポジトリ、ローカルパス |
| `--prompt TEXT\|FILE` | 専門用語などのヒント（Whisper の initial_prompt） |
| `--ref FILE...` | 参考資料（txt/md/pdf）から専門用語を抽出してヒントに追加 |
| `--section-min 5` | Markdown の見出し間隔（分） |
| `--fillers FILE` | フィラー語リストの差し替え |
| `--out DIR` / `--work DIR` | 出力先 / 処理中ファイルの置き場 |
| `--keep-wav` / `--force` | 一時wavを残す / キャッシュを無視して再文字起こし |
| `--review` | 要確認リスト `_review.md` を出力（表記揺れ＝ルール、聞き間違いの疑い＝ローカルLLM） |
| `--no-llm` | `--review` でLLMを使わず、表記揺れだけを検出 |
| `--llm-model` / `--llm-url` | 点検モデル（既定 `qwen3-14b-mlx`）/ OpenAI互換ローカルサーバー（既定 LM Studio `http://localhost:1234/v1`、localhost以外は拒否） |

### `--review` の準備（LM Studio）

```bash
lms get https://huggingface.co/lmstudio-community/Qwen3-14B-MLX-4bit   # 約8.3GB
lms server start
lms load qwen3-14b-mlx
```

メモリ16GBで動作確認済み（Whisperの処理が終わってからLLMを使う順番です）。`--prompt` や `--ref` の用語はLLMにも用語集として渡します。

## 出力

- `{名前}.md` — フィラー除去後。`## [00:05:00]` 見出しで区切り、段落整形
- `{名前}_raw.md` — フィラー除去前のWhisper出力（タイムスタンプ付き）。校正・検証用
- `{名前}_review.md` — `--review` 時の要確認リスト（語単位の時刻・種類・該当箇所・【】付きの本文・候補・備考）。備考中のLLM向け行番号は時刻に置き換え済み。LLMの応答は `work/{名前}_llm.json` にキャッシュ
- `work/{名前}.json` には単語ごとの開始時刻も保存する（この機能より前のキャッシュでは、時刻は行の先頭になる）
- `{名前}.srt` / `{名前}.vtt` — 字幕。フィラー除去済み、1枚32字以内に句読点優先で分割し、時間は文字数比で割り振り
- `work/{名前}.json` — 生データのキャッシュ。再実行時はこれを使い、後処理と出力だけをやり直す（再文字起こしは `--force`）

## 設計のポイント

- **音声を手動で分割しない**：Whisper は内部で30秒単位に処理するため、分割・連結によるつなぎ目の文切れや重複が起きません。
- **幻覚対策**：`condition_on_previous_text=False`、`no_speech_threshold`・`compression_ratio_threshold`・`logprob_threshold`、`hallucination_silence_threshold`（要 word_timestamps）に加え、後処理で同一文の連続・フレーズ反復と、長い無音（20秒以上）の前後に孤立した定型句を除去します。後処理はキャッシュにも毎回適用されるので、ルールを改善すれば再文字起こしなしで反映されます。
- **フィラー除去で意味のある語を消さない**：通常の語は「文頭か句読点の直後に単独で現れたとき」だけ除去します（「あの本」の「あの」は残る）。先頭に `*` を付けた語は文が続いても除去します（例: `*えーと`）。
- **参考資料からの用語抽出**：カタカナ語・英字・漢字3字以上の頻出語を、Whisper の prompt 上限（約224トークン）に収まる約200字まで使います。使われた prompt は `work/{名前}_prompt.txt` に保存されます。資料を変えたら `--force` を付けてください。
- **モデル切り替え**：`--model kotoba` で日本語特化の kotoba-whisper v2.0（MLX変換版 `kaiinui/kotoba-whisper-v2.0-mlx`、第三者による変換）を使えます。モデルを変えたら `--force` が必要です。

## できないこと

- 話者の区別（話者分離）は未対応です。
- LLM による要約・言い換え・自動修正はしません。原文に忠実な文字起こしを出すツールです（LLMは要確認の場所を指すだけ）。
- `--review` は誤認識をすべて見つけるものではありません。納品品質には人の確認が必要です。
- Apple Silicon Mac 専用です（mlx-whisper のため）。

## テスト

```bash
uv run --with pypdf python -m unittest discover -s tests
```

仕様書は [`.claude/SPEC.md`](.claude/SPEC.md)。
