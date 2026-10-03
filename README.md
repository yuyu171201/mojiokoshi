# mojiokoshi — 講義録音の文字起こし（ローカルWhisper）

.qta などの講義録音を、Mac上の mlx-whisper で文字起こしし、タイムスタンプ見出し付きMarkdownにします。外部サーバーへの送信・API費用なし。

## セットアップ（Apple Silicon Mac）
```bash
brew install ffmpeg uv
```
Pythonと依存関係（mlx-whisper）は `uv run` が初回に自動で用意します（`transcribe.py` 冒頭のインラインメタデータ、`requirements.txt` と同内容）。

## 使い方
1. 音声（.qta など）を `src/` に置く
2. 実行する
```bash
uv run transcribe.py lecture                       # src/lecture.qta（拡張子は省略可）
uv run transcribe.py                               # src/内のファイルを番号で選択
uv run transcribe.py lecture --prompt terms.txt    # 専門用語を渡す
```
3. `out/` に `lecture.md`（読み用）と `lecture_raw.md`（検証用）が出力される

オプション: `--model MODEL`（プリセット `turbo`/`large-v3`/`kotoba`、HFリポジトリ、ローカルパス）, `--prompt TEXT|FILE`, `--ref FILE...`, `--section-min 5`, `--out DIR`, `--work DIR`, `--keep-wav`, `--fillers FILE`, `--force`

## 参考資料で精度を上げる
```bash
uv run transcribe.py lecture --ref slides.pdf notes.md --prompt "経済学の講義です。"
```
`--ref`（txt/md/pdf、複数可）から頻出する専門用語（カタカナ語・英字・漢字3字以上）を抽出し、`--prompt` の後ろに足して Whisper の initial_prompt に渡します。使われたpromptは `work/{名前}_prompt.txt` に保存されます。
- Whisperのpromptは約224トークンが上限なので、資料全文は渡せません。抽出語は約200字に収まる分だけ使います。重要語を確実に入れたいときは `--prompt` に直接書いてください。
- キャッシュがあると再文字起こしされないため、資料を変えたら `--force` を付けてください。

## フォルダ構成
- `src/` — 入力音声の置き場
- `work/` — 処理中ファイル（一時wav、JSONキャッシュ）。`--work` で変更
- `out/` — 成果物（md）。`--out` で変更

各フォルダは実行時に自動作成されます。

## 出力
- `{名前}.md` — フィラー除去後。`## [00:05:00]` 見出しで区切り、段落整形
- `{名前}_raw.md` — フィラー除去前（タイムスタンプ付き）
- `work/{名前}.json` — 生データのキャッシュ（`work/`内）。再実行時はこれを使い、フィラー除去とmd出力のみやり直す（再文字起こしは `--force`）

## フィラー設定
`--fillers fillers.txt`（1行1語、`#`でコメント）。通常の語は「文頭/読点直後に単独で現れたとき」のみ除去（例: 「あの本」は残る）。先頭に `*` を付けた語は文が続いても除去（例: `*えーと`）。未指定時は内蔵リストを使用。

## モデルの切り替え
`--model kotoba` で日本語特化の kotoba-whisper v2.0（MLX変換版 `kaiinui/kotoba-whisper-v2.0-mlx`、第三者による変換）を使えます。初回はダウンロードあり。モデルを変えたら `--force` で再文字起こしが必要です。

## 幻覚対策
`condition_on_previous_text=False`、`no_speech_threshold`・`compression_ratio_threshold`・`logprob_threshold`、`hallucination_silence_threshold`（要word_timestamps）、同一文の連続・フレーズ反復の後処理除去、長い無音（20秒以上）の前後に孤立した「はい」「以上です」などの定型句の除去（キャッシュにも再適用されます）。

## 備考
- 仕様書は `.claude/SPEC.md`。
- LLMによる整形は対象外。必要なら出力mdをClaudeのチャットに貼ってください。

## テスト
```bash
uv run --with pypdf python -m unittest discover -s tests
```

## 変更履歴
- フォルダ構成を整理（`src/` 入力、`work/` 処理中、`out/` 成果物）。仕様書は `.claude/SPEC.md` へ移動
- `src/` 内のファイルを名前だけ、または番号選択で指定可能に
- `--ref` で参考資料（txt/md/pdf）から専門用語を抽出して initial_prompt に追加
- 長い無音後に出る定型句の幻覚（「はい」「以上です」など）を除去
- `--model` のプリセット（`turbo` / `large-v3` / `kotoba`）を追加
- 音声長と処理速度のログ表示、単体テスト追加
