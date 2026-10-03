#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["mlx-whisper>=0.4.0", "pypdf>=4.0"]
# ///
"""講義録音(.qta等)をローカルWhisper(mlx-whisper)で文字起こししてMarkdownにする。"""
import argparse
import collections
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
MODEL_PRESETS = {
    "turbo": DEFAULT_MODEL,
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    # 日本語特化 kotoba-whisper v2.0 のMLX変換版（第三者による変換）
    "kotoba": "kaiinui/kotoba-whisper-v2.0-mlx",
}

# 単独で現れたときだけ除去する語（直後が読点・句点・文末・長音のときのみ）
DEFAULT_STANDALONE_FILLERS = ["あのー", "あの", "まあ", "まー", "ええと", "ええ"]
# 直後に文が続いても除去してよい語
DEFAULT_ANYWHERE_FILLERS = ["えーっと", "えーと", "えっと", "えー", "えぇー", "えぇ", "うーん", "うーむ", "んー"]

PUNCT = "、。！？!?,. 　"


def log(msg, t0=None):
    el = f" [{time.time() - t0:6.1f}s]" if t0 is not None else ""
    print(f"{time.strftime('%H:%M:%S')}{el} {msg}", file=sys.stderr, flush=True)


def fmt_ts(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ---------- 1. 変換 ----------
def convert_to_wav(src, wav):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
    subprocess.run(cmd, check=True)


# ---------- 2. 文字起こし ----------
def load_prompt(value):
    if not value:
        return None
    p = Path(value)
    try:
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return value


# ---------- 参考資料 → initial_prompt ----------
PROMPT_MAX_CHARS = 200  # Whisperのprompt上限は約224トークンのため、余裕を見て制限
_TERM = re.compile(r"[ァ-ヶー]{3,}|[A-Za-z][A-Za-z0-9\-\.]{2,}|[一-龥々]{3,}")


def read_ref(path):
    p = Path(path)
    if not p.is_file():
        sys.exit(f"参考資料が見つかりません: {p}")
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(pg.extract_text() or "" for pg in PdfReader(p).pages)
    return p.read_text(encoding="utf-8", errors="ignore")


def extract_terms(text, limit_chars):
    """頻出する専門用語候補（カタカナ語・英字・漢字3字以上）を、文字数上限まで集める。"""
    counts = collections.Counter(_TERM.findall(text))
    terms, used = [], 0
    for term, n in counts.most_common():
        if n < 2 and len(counts) > 60:  # 候補が多いときは1回きりの語を捨てる
            break
        if used + len(term) + 1 > limit_chars:
            break
        terms.append(term)
        used += len(term) + 1
    return terms


def build_prompt(prompt_arg, refs):
    base = load_prompt(prompt_arg) or ""
    if not refs:
        return base or None
    text = "\n".join(read_ref(r) for r in refs)
    room = max(PROMPT_MAX_CHARS - len(base), 0)
    terms = extract_terms(text, room)
    return (base + " " + "、".join(terms)).strip() if terms else (base or None)


def audio_duration(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", str(path)],
                             capture_output=True, text=True, check=True).stdout
        return float(out.strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def run_whisper(wav, model, prompt):
    import mlx_whisper
    kwargs = dict(
        path_or_hf_repo=model,
        language="ja",
        task="transcribe",
        verbose=False,  # tqdmの進捗バー（%・残り時間）を表示
        condition_on_previous_text=False,
        temperature=(0.0, 0.2, 0.4, 0.6),
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        word_timestamps=True,
        hallucination_silence_threshold=2.0,  # 無音後の幻覚セグメントをスキップ
    )
    if prompt:
        kwargs["initial_prompt"] = prompt
    return mlx_whisper.transcribe(str(wav), **kwargs)


def extract_segments(result):
    return [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
            for s in result["segments"] if s["text"].strip()]


# ---------- 幻覚の後処理 ----------
_REPEAT = re.compile(r"(.{2,30}?)\1{2,}", re.S)


def collapse_repeats(text):
    return _REPEAT.sub(r"\1", text)


def dedupe_segments(segments):
    out, prev = [], None
    for s in segments:
        text = collapse_repeats(s["text"])
        key = re.sub(r"[\s、。！？!?,.]", "", text)
        if not key or key == prev:
            continue
        out.append({**s, "text": text})
        prev = key
    return out


# 長い無音の後に出がちな定型フレーズの幻覚
STOCK_HALLUCINATIONS = {"はい", "以上です", "ごめんなさい", "ありがとうございました", "ご視聴ありがとうございました",
                        "おやすみなさい", "ご清聴ありがとうございました", "お疲れ様でした"}
ISOLATION_GAP_SEC = 20.0  # 前後どちらかにこれ以上の空白がある単独の短い定型句は幻覚とみなす


def drop_isolated_stock_phrases(segments):
    out = []
    for i, s in enumerate(segments):
        key = re.sub(r"[\s、。！？!?,.]", "", s["text"])
        if key in STOCK_HALLUCINATIONS and s["end"] - s["start"] <= 5:
            gap_prev = s["start"] - segments[i - 1]["end"] if i > 0 else ISOLATION_GAP_SEC
            gap_next = segments[i + 1]["start"] - s["end"] if i + 1 < len(segments) else ISOLATION_GAP_SEC
            if max(gap_prev, gap_next) >= ISOLATION_GAP_SEC:
                continue
        out.append(s)
    return out


def clean_segments(segments):
    return drop_isolated_stock_phrases(dedupe_segments(segments))


# ---------- 3. フィラー除去 ----------
def load_fillers(path):
    """1行1語。先頭が '*' の語は文が続いても除去、それ以外は単独出現のみ除去。"""
    if not path:
        return DEFAULT_STANDALONE_FILLERS, DEFAULT_ANYWHERE_FILLERS
    standalone, anywhere = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        (anywhere if line.startswith("*") else standalone).append(line.lstrip("*"))
    return standalone, anywhere


def build_filler_regex(standalone, anywhere):
    def alt(words):
        return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    parts = []
    if anywhere:
        parts.append(rf"(?:{alt(anywhere)})[ー〜~]*")
    if standalone:
        parts.append(rf"(?:{alt(standalone)})[ー〜~]*(?=[、。,\s]|$)")
    # 文頭・句読点直後のみ。直後の読点類も一緒に消す
    return re.compile(rf"(?:(?<=^)|(?<=[{re.escape(PUNCT)}]))(?:{'|'.join(parts)})[、,\s]*")


def remove_fillers(text, rx):
    prev = None
    while prev != text:  # 「えーと、あのー、」のような連続に対応
        prev = text
        text = rx.sub("", text.lstrip())
    return text.strip()


# ---------- 4. Markdown出力 ----------
def write_raw_md(segments, path, title):
    lines = [f"# {title}（raw）", ""]
    lines += [f"[{fmt_ts(s['start'])}] {s['text']}" for s in segments]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_clean_md(segments, path, title, section_min, rx):
    section_sec = section_min * 60
    cleaned = []
    for s in segments:
        t = remove_fillers(s["text"], rx)
        if t and not re.fullmatch(r"[、。！？!?,.\s]*", t):
            cleaned.append({**s, "text": t})

    lines = [f"# {title}", ""]
    para, para_len, prev_end, cur_sec = [], 0, None, None

    def flush():
        nonlocal para, para_len
        if para:
            lines.extend(["".join(para), ""])
        para, para_len = [], 0

    for s in cleaned:
        sec = int(s["start"] // section_sec)
        if sec != cur_sec:
            flush()
            lines.extend([f"## [{fmt_ts(sec * section_sec)}]", ""])
            cur_sec = sec
        elif para and (s["start"] - prev_end >= 2.0 or
                       (para_len >= 150 and re.search(r"[。！？!?]$", para[-1]))):
            flush()
        para.append(s["text"])
        para_len += len(s["text"])
        prev_end = s["end"]
    flush()
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
AUDIO_EXTS = {".qta", ".m4a", ".mp3", ".wav", ".aac", ".flac", ".mp4", ".mov", ".ogg"}


def list_src_files():
    if not SRC_DIR.is_dir():
        return []
    return sorted(p for p in SRC_DIR.iterdir() if p.suffix.lower() in AUDIO_EXTS)


def resolve_input(arg):
    """省略時はsrc/から対話選択。名前だけ（拡張子なし可）ならsrc/内から探す。"""
    files = list_src_files()
    if arg is None:
        if not files:
            sys.exit(f"{SRC_DIR} に音声ファイルがありません")
        if len(files) == 1:
            return files[0]
        for i, f in enumerate(files, 1):
            print(f"  {i}. {f.name}", file=sys.stderr)
        try:
            n = int(input("番号を選択: "))
            return files[n - 1]
        except (ValueError, IndexError, EOFError):
            sys.exit("選択が不正です")
    p = Path(arg)
    if p.is_file():
        return p
    for f in files:
        if f.name == arg or f.stem == arg:
            return f
    sys.exit(f"入力ファイルが見つかりません: {arg}（src/ も検索しました）")


def main():
    ap = argparse.ArgumentParser(description="講義録音をローカルWhisperで文字起こししMarkdownにする")
    ap.add_argument("input", nargs="?", help="ファイルパス、またはsrc/内の名前（拡張子省略可）。省略でsrc/から選択")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"プリセット({'/'.join(MODEL_PRESETS)}) / HFリポジトリ / ローカルパス（既定: {DEFAULT_MODEL}）")
    ap.add_argument("--prompt", help="専門用語などの initial_prompt（文字列またはテキストファイル）")
    ap.add_argument("--ref", nargs="+", metavar="FILE",
                    help="参考資料（txt/md/pdf、複数可）。頻出する専門用語を抽出してpromptに加える")
    ap.add_argument("--section-min", type=float, default=5, help="見出しの間隔（分、既定5）")
    ap.add_argument("--out", type=Path, default=BASE_DIR / "out", help="成果物(md)の出力先（既定: out/）")
    ap.add_argument("--work", type=Path, default=BASE_DIR / "work", help="処理中ファイル(wav・JSONキャッシュ)の置き場（既定: work/）")
    ap.add_argument("--keep-wav", action="store_true", help="一時wavを削除しない")
    ap.add_argument("--fillers", help="フィラー設定ファイル（1行1語、先頭'*'で文中でも除去）")
    ap.add_argument("--force", action="store_true", help="JSONキャッシュを無視して再文字起こし")
    args = ap.parse_args()

    args.input = resolve_input(args.input)
    args.model = MODEL_PRESETS.get(args.model, args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    name = args.input.stem
    cache = args.work / f"{name}.json"
    t0 = time.time()

    if cache.exists() and not args.force:
        log(f"キャッシュを使用: {cache}（再文字起こしは --force）", t0)
        segments = json.loads(cache.read_text(encoding="utf-8"))["segments"]
    else:
        if not shutil.which("ffmpeg"):
            sys.exit("ffmpeg が見つかりません: brew install ffmpeg")
        wav = args.work / f"{name}.wav"
        try:
            prompt = build_prompt(args.prompt, args.ref)
            if prompt:
                (args.work / f"{name}_prompt.txt").write_text(prompt, encoding="utf-8")
                log(f"initial_prompt: {prompt}", t0)
            log("変換中: wav(16kHz/mono)へ変換", t0)
            convert_to_wav(args.input, wav)
            log("変換完了", t0)
            dur = audio_duration(wav)
            log(f"文字起こし中（モデル: {args.model}、音声長: {fmt_ts(dur) if dur else '不明'}）。"
                "初回はモデルのダウンロードあり", t0)
            t1 = time.time()
            result = run_whisper(wav, args.model, prompt)
            speed = f"（実時間の{dur / (time.time() - t1):.1f}倍速）" if dur else ""
            log(f"文字起こし完了{speed}", t0)
        finally:
            if not args.keep_wav:
                wav.unlink(missing_ok=True)
            else:
                log(f"wavを保持: {wav}")
        segments = extract_segments(result)
        cache.write_text(json.dumps(
            {"model": args.model, "input": args.input.name, "segments": segments},
            ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"キャッシュ保存: {cache}", t0)

    n = len(segments)
    segments = clean_segments(segments)  # キャッシュ後も適用し、ルール改善を再文字起こしなしで反映
    if len(segments) < n:
        log(f"幻覚・重複として{n - len(segments)}セグメントを除去", t0)
    rx = build_filler_regex(*load_fillers(args.fillers))
    raw, clean = args.out / f"{name}_raw.md", args.out / f"{name}.md"
    write_raw_md(segments, raw, name)
    write_clean_md(segments, clean, name, args.section_min, rx)
    log(f"出力完了: {clean} / {raw}", t0)


if __name__ == "__main__":
    main()
