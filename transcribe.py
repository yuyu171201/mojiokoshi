#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["mlx-whisper>=0.4.0", "pypdf>=4.0"]
# ///
"""録音(.qta/.m4a/.mp4等)をローカルWhisper(mlx-whisper)で文字起こしし、Markdown・字幕(SRT/VTT)にする。"""
import argparse
import collections
import json
import re
import shutil
import subprocess
import sys
import time
import unicodedata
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
    """セグメントを取り出す。単語ごとの開始時刻も [語, 秒] で残し、要確認リストで語の位置に飛べるようにする。"""
    out = []
    for s in result["segments"]:
        text = s["text"].strip()
        if not text:
            continue
        seg = {"start": float(s["start"]), "end": float(s["end"]), "text": text}
        if s.get("words"):
            seg["words"] = [[w["word"], round(float(w["start"]), 2)] for w in s["words"]]
        out.append(seg)
    return out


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
    # 文頭・句読点直後のみ。直後の句読点類も一緒に消す（「うーん。」で「。」だけ残るのを防ぐ）
    return re.compile(rf"(?:(?<=^)|(?<=[{re.escape(PUNCT)}]))(?:{'|'.join(parts)})[、。,\s]*")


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


# ---------- 5. 字幕出力（SRT / WebVTT） ----------
SUB_MAX_CHARS = 32  # 1枚の字幕の最大文字数（日本語で2行程度）
_SUB_BREAK = re.compile(r"(?<=[。！？!?])|(?<=[、,])")


def split_subtitle_text(text, max_chars=SUB_MAX_CHARS):
    """句読点を優先して max_chars 以下の塊に分ける。収まらない部分は文字数で切る。"""
    chunks, cur = [], ""
    for piece in (p for p in _SUB_BREAK.split(text) if p):
        while len(piece) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(piece[:max_chars])
            piece = piece[max_chars:]
        if len(cur) + len(piece) > max_chars:
            chunks.append(cur)
            cur = ""
        cur += piece
    if cur:
        chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


def subtitle_cues(segments, rx, max_chars=SUB_MAX_CHARS):
    """フィラー除去済みのセグメントを字幕の塊に分け、時間を文字数比で割り振る。"""
    cues = []
    for s in segments:
        text = remove_fillers(s["text"], rx)
        if not text or re.fullmatch(r"[、。！？!?,.\s]*", text):
            continue
        chunks = split_subtitle_text(text, max_chars)
        total = sum(len(c) for c in chunks)
        t, span = s["start"], max(s["end"] - s["start"], 0.0)
        for c in chunks:
            end = t + span * len(c) / total
            cues.append({"start": t, "end": end, "text": c})
            t = end
    return cues


def fmt_sub_ts(sec, sep):
    ms = int(round(sec * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d}{sep}{ms % 1000:03d}"


def write_srt(cues, path):
    blocks = [f"{i}\n{fmt_sub_ts(c['start'], ',')} --> {fmt_sub_ts(c['end'], ',')}\n{c['text']}\n"
              for i, c in enumerate(cues, 1)]
    path.write_text("\n".join(blocks), encoding="utf-8")


def write_vtt(cues, path):
    blocks = [f"{fmt_sub_ts(c['start'], '.')} --> {fmt_sub_ts(c['end'], '.')}\n{c['text']}\n" for c in cues]
    path.write_text("WEBVTT\n\n" + "\n".join(blocks), encoding="utf-8")


# ---------- 6. 要確認リスト（表記揺れ＝ルール、聞き間違いの疑い＝ローカルLLM） ----------
# 本文は書き換えない。人が音声で確認すべき「場所」だけを、語単位の時刻と前後の本文付きで一覧にする。
# （検証で、LLMの自動修正は「QWERTY→キーボード」のように正しい語を壊すことがあったため）
DEFAULT_LLM_URL = "http://localhost:1234/v1"
DEFAULT_LLM_MODEL = "qwen3-14b-mlx"
LLM_CHUNK_LINES = 40
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
KIND_VARIANT, KIND_MISHEAR, KIND_NUMBER = "表記揺れ", "聞き間違い?", "数字の食い違い?"


def fmt_ts_precise(sec):
    return f"{fmt_ts(sec)}.{int(sec * 10) % 10}"


def locate_time(seg, needle):
    """セグメント内で needle が始まる単語の時刻。単語の時刻がない古いキャッシュではセグメントの開始時刻。"""
    words = seg.get("words")
    if words:
        joined, starts = "", []
        for w, st in words:
            joined += w
            starts += [st] * len(w)
        i = joined.find(needle)
        if i < 0:  # 単語側の空白などで一致しないとき
            stripped = [(c, s) for c, s in zip(joined, starts) if not c.isspace()]
            i2 = "".join(c for c, _ in stripped).find(needle.replace(" ", ""))
            if i2 >= 0:
                return stripped[i2][1]
        else:
            return starts[i]
    return seg["start"]


def mark_context(text, needle, width=25):
    """本文中の needle を【】で囲み、前後 width 字に切り詰める。"""
    i = text.find(needle)
    if i < 0:
        return text[:width * 2] + ("…" if len(text) > width * 2 else "")
    a, b = max(0, i - width), min(len(text), i + len(needle) + width)
    return (("…" if a else "") + text[a:i] + "【" + needle + "】" + text[i + len(needle):b]
            + ("…" if b < len(text) else ""))


# --- 表記揺れ（ルール） ---
_VARIANT_WORD = re.compile(r"[ァ-ヶ][ァ-ヶー・]+|[A-Za-zＡ-Ｚａ-ｚ][A-Za-z0-9Ａ-Ｚａ-ｚ０-９\-\.]+")


def kata_to_hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def norm_variant(s):
    """表記の違い（ひらがな/カタカナ・全角/半角・大文字/小文字・長音・中黒）を無視した比較キー。"""
    s = unicodedata.normalize("NFKC", s)
    s = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)
    return s.replace("・", "").replace("ー", "").lower()


def _variant_pattern(w):
    if re.fullmatch(r"[ぁ-ゖー]+", w):
        return re.compile(re.escape(w))  # ひらがなは助詞と続くので境界を見ない（3字以上に限定済み）
    if re.match(r"[ァ-ヶ]", w):
        return re.compile(rf"(?<![ァ-ヶー・]){re.escape(w)}(?![ァ-ヶー・])")
    return re.compile(rf"(?<![A-Za-z0-9Ａ-Ｚａ-ｚ０-９]){re.escape(w)}(?![A-Za-z0-9Ａ-Ｚａ-ｚ０-９])")


def find_variants(segments):
    """同じ語の表記違いを探し、少数派の表記の出現箇所を要確認として返す。"""
    text = "\n".join(s["text"] for s in segments)
    forms = set(_VARIANT_WORD.findall(text))
    for w in list(forms):  # 3字以上のカタカナ語は、ひらがな表記（リンゴ/りんご）も候補にする
        if re.fullmatch(r"[ァ-ヶー]{3,}", w):
            hira = kata_to_hira(w)
            if hira in text:
                forms.add(hira)
    groups = collections.defaultdict(dict)
    for w in forms:
        n = sum(len(_variant_pattern(w).findall(s["text"])) for s in segments)
        if n:
            groups[norm_variant(w)][w] = n
    rows = []
    for variants in groups.values():
        if len(variants) < 2:
            continue
        major = max(variants, key=lambda w: (variants[w], len(w)))
        counts = "、".join(f"{w}×{n}" for w, n in sorted(variants.items(), key=lambda x: -x[1]))
        for w in variants:
            if w == major:
                continue
            for s in segments:
                if _variant_pattern(w).search(s["text"]):
                    rows.append({"time": locate_time(s, w), "kind": KIND_VARIANT, "target": w,
                                 "context": mark_context(s["text"], w), "candidate": major,
                                 "note": f"全体の表記: {counts}"})
    return rows


# --- 聞き間違いの疑い（ローカルLLM） ---
LLM_SYSTEM = """日本語の音声認識（文字起こし）結果を点検します。入力は「行番号<TAB>本文」の一覧です。
音声認識は、音が似た別の語に取り違えることがあります。取り違えられた結果は、文法的には一応成り立つが、話の内容として不自然な文になりがちです。
例: 「明日しようを確認します」は「明日仕様を確認します」の聞き間違い（「しよう」では何を確認するのかが不明）。
例: 「この装置で生産性が構造した」は「向上した」の聞き間違い（「構造した」では意味が通らない）。

各行について「話し手は本当にこう言ったか？音が似た別の語の方が自然ではないか？」を考え、疑わしい語を issues に入れてください。
同じ事柄の数字・日付・固有名詞が行どうしで食い違う場合は、両方の行をそれぞれ issues に入れてください（どちらが正しいかは決めつけない）。
{glossary}
規則:
- wrong は行本文にそのまま含まれる最小限の文字列、guess は話し手が実際に言ったと思われる語
- 言い回しの好み・口語・敬語・フィラー（えーと等）・句読点・表記の統一は対象外
- 問題がなければ空の配列を返す"""

LLM_SCHEMA = {
    "type": "object",
    "properties": {"issues": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "wrong": {"type": "string"},
            "guess": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["id", "wrong", "guess", "reason"],
    }}},
    "required": ["issues"],
}


def check_local_url(url):
    import urllib.parse
    host = urllib.parse.urlparse(url).hostname
    if host not in LOCAL_HOSTS:
        sys.exit(f"--llm-url はローカル（{', '.join(sorted(LOCAL_HOSTS))}）のみ指定できます: {url}")


def llm_system_prompt(glossary):
    g = f"\n用語集（この録音で使われる正しい表記）: {glossary}\n" if glossary else ""
    return LLM_SYSTEM.format(glossary=g)


def make_llm_ask(url, model, system, timeout=900):
    """行番号付きテキストを渡すと issues のリストを返す関数を作る。"""
    import urllib.error
    import urllib.request

    def ask(user_text):
        body = {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_text}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "issues", "strict": True, "schema": LLM_SCHEMA}},
        }
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                content = json.load(r)["choices"][0]["message"]["content"]
        except urllib.error.URLError as e:
            sys.exit(f"ローカルLLMに接続できません（{url}）: {e}\n"
                     f"LM Studio を起動してモデルを読み込むか、--no-llm を付けてください: "
                     f"lms server start && lms load {model}")
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        try:
            return json.loads(content).get("issues", [])
        except json.JSONDecodeError:
            log("LLMの応答をJSONとして読めなかったため、この塊は点検なしで続行します")
            return []
    return ask


def collect_issues(segments, ask, chunk=LLM_CHUNK_LINES, t0=None):
    """セグメントを塊に分けてLLMに渡し、行番号（1始まり・全体通し）付きの指摘を集める。"""
    issues = []
    for start in range(0, len(segments), chunk):
        part = segments[start:start + chunk]
        text = "\n".join(f"{start + i}\t{s['text']}" for i, s in enumerate(part, 1))
        found = ask(text)
        for it in found:
            if isinstance(it, dict) and isinstance(it.get("id"), int) and start < it["id"] <= start + len(part):
                issues.append(it)
        log(f"LLM点検 {min(start + chunk, len(segments))}/{len(segments)}行（指摘 {len(found)}件）", t0)
    return issues


_NUMERAL = re.compile(r"[0-9０-９〇一二三四五六七八九十百千万億]")
_STYLE_REASON = re.compile(r"口語|より自然|より正式|より適切|丁寧|自然な表現|表現の方が|一般的な表記|書き言葉")
_ASR_REASON = re.compile(r"聞き間違|聞き違|誤認識|音声認識|聞き取り")


_PUNCT_SPACE = re.compile(r"[\s、。，．,.！？!?…・「」『』（）()]")


def diff_core(a, b):
    """共通する前後を削り、実際に違う部分だけを返す（例: 入れだけでは / 入れただけでは → '' / 'た'）。"""
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    return a[p:len(a) - s], b[p:len(b) - s]


def is_noise(wrong, guess, reason):
    """LLMの指摘のうち、聞き間違いではないもの（表記・付け足し・句読点・助詞・言い回しの好み）を捨てる。"""
    cw, cg = diff_core(wrong, guess)
    if not cw or not cg:
        return True  # 語・読点の付け足しや削除（皿→お皿、多分→多分、）は文の書き換え
    if _PUNCT_SPACE.sub("", cw) == _PUNCT_SPACE.sub("", cg):
        return True  # 句読点だけの違い
    if norm_variant(cw) == norm_variant(cg):
        return True  # 表記だけの違いはルール側（表記揺れ）で扱う
    if re.fullmatch(r"[ぁ-ゖ]{1,2}", cw) and re.fullmatch(r"[ぁ-ゖ]{1,2}", cg):
        return True  # 助詞などの短いひらがなの入れ替え（先生や→先生に）は言い回しの範囲
    return bool(_STYLE_REASON.search(reason)) and not _ASR_REASON.search(reason)


def is_number_issue(wrong, guess):
    """違う部分に数字があるときだけ「数字の食い違い」とみなす（三角図→三角形は数字ではない）。"""
    cw, cg = diff_core(wrong, guess)
    return bool(_NUMERAL.search(cw) or _NUMERAL.search(cg))


_ROW_REF = re.compile(r"行\s*(\d+)|(\d+)\s*行目?")


def rows_to_times(text, segments):
    """理由文中の「7行」「行7」などのLLM向け行番号を、人が音声で探せる時刻に置き換える。"""
    def sub(m):
        n = int(m.group(1) or m.group(2))
        return f"[{fmt_ts(segments[n - 1]['start'])}]" if 1 <= n <= len(segments) else m.group(0)
    return _ROW_REF.sub(sub, text)


def issues_to_rows(segments, issues):
    """LLMの指摘を検証・整理して要確認リストの行にする。同じ指摘の重複はまとめる。"""
    rows, seen, dropped = [], {}, 0
    for it in sorted(issues, key=lambda x: x["id"]):
        s = segments[it["id"] - 1]
        wrong, guess = str(it.get("wrong", "")).strip(), str(it.get("guess", "")).strip()
        reason = rows_to_times(str(it.get("reason", "")), segments)
        if not wrong or not guess or wrong == guess or wrong not in s["text"] or is_noise(wrong, guess, reason):
            dropped += 1
            continue
        if (wrong, guess) in seen:
            seen[(wrong, guess)]["dup"] += 1
            continue
        kind = KIND_NUMBER if is_number_issue(wrong, guess) else KIND_MISHEAR
        row = {"time": locate_time(s, wrong), "kind": kind, "target": wrong,
               "context": mark_context(s["text"], wrong), "candidate": guess, "note": reason, "dup": 0}
        seen[(wrong, guess)] = row
        rows.append(row)
    return rows, dropped


def llm_rows(segments, name, args, t0, ask=None):
    """LLMの指摘をキャッシュ付きで取得し、要確認リストの行を返す。"""
    import hashlib
    system = llm_system_prompt(args.glossary)
    key = hashlib.sha256(json.dumps([args.llm_model, system, [s["text"] for s in segments]],
                                    ensure_ascii=False).encode()).hexdigest()
    cache = args.work / f"{name}_llm.json"
    issues = None
    if cache.exists() and not args.force:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("key") == key:
            issues = data["issues"]
            log(f"LLM点検のキャッシュを使用: {cache}", t0)
    if issues is None:
        log(f"ローカルLLMで聞き間違いを点検中（{args.llm_model}、{len(segments)}行）", t0)
        ask = ask or make_llm_ask(args.llm_url, args.llm_model, system)
        issues = collect_issues(segments, ask, t0=t0)
        cache.write_text(json.dumps({"key": key, "model": args.llm_model, "issues": issues},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    rows, dropped = issues_to_rows(segments, issues)
    if dropped:
        log(f"LLMの指摘のうち{dropped}件を除外（行にない語・表記だけの違い・言い回しの提案・付け足し）", t0)
    return rows


def write_review_md(rows, path, title, llm_model=None):
    def cell(s):
        return str(s).replace("|", "\\|").replace("\n", " ")
    rows = sorted(rows, key=lambda r: r["time"])
    by_kind = collections.Counter(r["kind"] for r in rows)
    summary = "、".join(f"{k} {by_kind[k]}件" for k in (KIND_MISHEAR, KIND_NUMBER, KIND_VARIANT) if by_kind[k])
    src = f"表記揺れはルールで、聞き間違いの疑いはローカルLLM（{llm_model}）で検出" if llm_model \
        else "表記揺れをルールで検出（LLM点検なし）"
    lines = [f"# {title}（要確認リスト）", "",
             f"{src}しました。本文は書き換えていません。{summary or '指摘はありませんでした'}。",
             "時刻の位置の音声を聞き、直すかどうかを判断してください。候補は推測で、正解とは限りません。", ""]
    if rows:
        lines += ["| 時刻 | 種類 | 該当箇所 | 本文 | 候補 | 備考 |", "|---|---|---|---|---|---|"]
        for r in rows:
            note = r["note"] + (f"（同じ指摘が他に{r['dup']}か所）" if r.get("dup") else "")
            lines.append(f"| {fmt_ts_precise(r['time'])} | {r['kind']} | {cell(r['target'])} "
                         f"| {cell(r['context'])} | {cell(r['candidate'])} | {cell(note)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return by_kind


OUTPUT_FORMATS = ("md", "srt", "vtt")


def parse_formats(value):
    fmts = [f.strip().lower() for f in value.split(",") if f.strip()]
    bad = [f for f in fmts if f not in OUTPUT_FORMATS]
    if bad or not fmts:
        raise argparse.ArgumentTypeError(f"出力形式は {'/'.join(OUTPUT_FORMATS)} からカンマ区切りで指定してください")
    return fmts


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


def transcribe_file(path, args, t0):
    """1ファイルを文字起こしし、キャッシュ済みセグメントを返す。"""
    name = path.stem
    cache = args.work / f"{name}.json"
    if cache.exists() and not args.force:
        log(f"キャッシュを使用: {cache}（再文字起こしは --force）", t0)
        return json.loads(cache.read_text(encoding="utf-8"))["segments"]
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg が見つかりません: brew install ffmpeg")
    wav = args.work / f"{name}.wav"
    try:
        prompt = build_prompt(args.prompt, args.ref)
        if prompt:
            (args.work / f"{name}_prompt.txt").write_text(prompt, encoding="utf-8")
            log(f"initial_prompt: {prompt}", t0)
        log("変換中: wav(16kHz/mono)へ変換", t0)
        convert_to_wav(path, wav)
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
        {"model": args.model, "input": path.name, "segments": segments},
        ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"キャッシュ保存: {cache}", t0)
    return segments


def write_outputs(segments, name, args, rx, t0):
    n = len(segments)
    segments = clean_segments(segments)  # キャッシュ後も適用し、ルール改善を再文字起こしなしで反映
    if len(segments) < n:
        log(f"幻覚・重複として{n - len(segments)}セグメントを除去", t0)
    written = []
    if args.review:
        rows = find_variants(segments)
        if not args.no_llm:
            rows += llm_rows(segments, name, args, t0)
        review_path = args.out / f"{name}_review.md"
        by_kind = write_review_md(rows, review_path, name, None if args.no_llm else args.llm_model)
        log("要確認: " + ("、".join(f"{k} {n}件" for k, n in by_kind.items()) or "なし"), t0)
        written.append(review_path)
    if "md" in args.format:
        raw, clean = args.out / f"{name}_raw.md", args.out / f"{name}.md"
        write_raw_md(segments, raw, name)
        write_clean_md(segments, clean, name, args.section_min, rx)
        written += [clean, raw]
    if "srt" in args.format or "vtt" in args.format:
        cues = subtitle_cues(segments, rx)
        if "srt" in args.format:
            write_srt(cues, args.out / f"{name}.srt")
            written.append(args.out / f"{name}.srt")
        if "vtt" in args.format:
            write_vtt(cues, args.out / f"{name}.vtt")
            written.append(args.out / f"{name}.vtt")
    log("出力完了: " + " / ".join(str(p) for p in written), t0)


def main():
    ap = argparse.ArgumentParser(description="録音（講義・会議・インタビュー・動画）をローカルWhisperで文字起こしし、Markdown・字幕にする")
    ap.add_argument("input", nargs="*", help="ファイルパス、またはsrc/内の名前（拡張子省略可、複数可）。省略でsrc/から選択")
    ap.add_argument("--all", action="store_true", help="src/内の音声・動画をすべて処理する")
    ap.add_argument("--format", type=parse_formats, default=["md"],
                    help="出力形式をカンマ区切りで（md/srt/vtt、既定: md）。例: --format md,srt")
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
    ap.add_argument("--review", action="store_true",
                    help="要確認リスト {名前}_review.md を出力する（表記揺れ＝ルール、聞き間違いの疑い＝ローカルLLM）。本文は書き換えない")
    ap.add_argument("--no-llm", action="store_true", help="--review でLLMを使わず、表記揺れだけを検出する")
    ap.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help=f"点検に使うモデル（既定: {DEFAULT_LLM_MODEL}）")
    ap.add_argument("--llm-url", default=DEFAULT_LLM_URL,
                    help=f"OpenAI互換ローカルサーバー（既定: {DEFAULT_LLM_URL} = LM Studio）。localhostのみ")
    args = ap.parse_args()
    if args.review and not args.no_llm:
        check_local_url(args.llm_url)
        args.glossary = build_prompt(args.prompt, args.ref)

    if args.all:
        inputs = list_src_files()
        if not inputs:
            sys.exit(f"{SRC_DIR} に音声ファイルがありません")
    elif args.input:
        inputs = [resolve_input(a) for a in args.input]
    else:
        inputs = [resolve_input(None)]
    stems = [p.stem for p in inputs]
    dup = sorted({s for s in stems if stems.count(s) > 1})
    if dup:
        sys.exit(f"同じ名前のファイルがあり出力が上書きされます: {', '.join(dup)}（ファイル名を変えてください）")

    args.model = MODEL_PRESETS.get(args.model, args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    rx = build_filler_regex(*load_fillers(args.fillers))
    t0 = time.time()

    for i, path in enumerate(inputs, 1):
        if len(inputs) > 1:
            log(f"=== [{i}/{len(inputs)}] {path.name} ===", t0)
        segments = transcribe_file(path, args, t0)
        write_outputs(segments, path.stem, args, rx, t0)


if __name__ == "__main__":
    main()
