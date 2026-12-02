import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transcribe as t


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


class FillerTest(unittest.TestCase):
    def setUp(self):
        self.rx = t.build_filler_regex(*t.load_fillers(None))

    def f(self, text):
        return t.remove_fillers(text, self.rx)

    def test_removes_leading_fillers(self):
        self.assertEqual(self.f("えーと、今日はテーマです。"), "今日はテーマです。")
        self.assertEqual(self.f("あのー、えーと、はい"), "はい")

    def test_after_punctuation(self):
        self.assertEqual(self.f("以上です。まあ、次に進みます。"), "以上です。次に進みます。")

    def test_filler_with_period_leaves_no_stray_period(self):
        self.assertEqual(self.f("うーん。イベントは延期です。"), "イベントは延期です。")
        self.assertEqual(self.f("件です。えー。次に"), "件です。次に")

    def test_keeps_meaningful_words(self):
        self.assertEqual(self.f("あの本を読んだ。"), "あの本を読んだ。")
        self.assertEqual(self.f("まあいいか。"), "まあいいか。")


class HallucinationTest(unittest.TestCase):
    def test_collapse_repeats(self):
        self.assertEqual(t.collapse_repeats("ありがとうございますありがとうございますありがとうございます"), "ありがとうございます")

    def test_consecutive_duplicates(self):
        out = t.dedupe_segments([seg(0, 2, "これは例です。"), seg(2, 4, "これは例です。"), seg(4, 6, "次です。")])
        self.assertEqual([s["text"] for s in out], ["これは例です。", "次です。"])

    def test_isolated_stock_phrase_dropped(self):
        segs = [seg(0, 5, "講義です。"), seg(5, 6, "続きです。"), seg(500, 502, "はい"), seg(1000, 1005, "再開します。")]
        self.assertEqual([s["text"] for s in t.clean_segments(segs)], ["講義です。", "続きです。", "再開します。"])

    def test_conversational_hai_kept(self):
        segs = [seg(0, 5, "いいですか。"), seg(6, 7, "はい"), seg(8, 12, "では進めます。")]
        self.assertEqual(len(t.clean_segments(segs)), 3)


class MarkdownTest(unittest.TestCase):
    def test_sections_and_raw(self):
        import tempfile
        segs = [seg(1, 3, "えーと、始めます。"), seg(301, 303, "二つ目です。")]
        rx = t.build_filler_regex(*t.load_fillers(None))
        with tempfile.TemporaryDirectory() as d:
            md, raw = Path(d) / "a.md", Path(d) / "a_raw.md"
            t.write_clean_md(segs, md, "a", 5, rx)
            t.write_raw_md(segs, raw, "a")
            text = md.read_text(encoding="utf-8")
            self.assertIn("## [00:00:00]", text)
            self.assertIn("## [00:05:00]", text)
            self.assertNotIn("えーと", text)
            self.assertIn("えーと", raw.read_text(encoding="utf-8"))


class SubtitleTest(unittest.TestCase):
    def setUp(self):
        self.rx = t.build_filler_regex(*t.load_fillers(None))

    def test_split_prefers_punctuation(self):
        chunks = t.split_subtitle_text("今日は三つの議題があります。まず予算、次に日程、最後に担当です。", 16)
        self.assertEqual(chunks, ["今日は三つの議題があります。", "まず予算、次に日程、", "最後に担当です。"])
        self.assertTrue(all(len(c) <= 16 for c in chunks))

    def test_split_hard_cuts_long_run(self):
        chunks = t.split_subtitle_text("あ" * 70, 32)
        self.assertEqual([len(c) for c in chunks], [32, 32, 6])

    def test_cues_cover_segment_without_overlap(self):
        cues = t.subtitle_cues([seg(10.0, 20.0, "えーと、" + "あ" * 40 + "。")], self.rx)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0]["start"], 10.0)
        self.assertAlmostEqual(cues[-1]["end"], 20.0)
        self.assertAlmostEqual(cues[0]["end"], cues[1]["start"])
        self.assertNotIn("えーと", "".join(c["text"] for c in cues))

    def test_filler_only_segment_dropped(self):
        self.assertEqual(t.subtitle_cues([seg(0, 1, "えーと、")], self.rx), [])

    def test_srt_and_vtt_format(self):
        import tempfile
        cues = [{"start": 3661.5, "end": 3663.25, "text": "こんにちは。"}]
        with tempfile.TemporaryDirectory() as d:
            srt, vtt = Path(d) / "a.srt", Path(d) / "a.vtt"
            t.write_srt(cues, srt)
            t.write_vtt(cues, vtt)
            self.assertEqual(srt.read_text(encoding="utf-8"),
                             "1\n01:01:01,500 --> 01:01:03,250\nこんにちは。\n")
            self.assertEqual(vtt.read_text(encoding="utf-8"),
                             "WEBVTT\n\n01:01:01.500 --> 01:01:03.250\nこんにちは。\n")

    def test_parse_formats(self):
        self.assertEqual(t.parse_formats("md, SRT"), ["md", "srt"])
        with self.assertRaises(Exception):
            t.parse_formats("docx")


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.segs = [
            {"start": 10.0, "end": 15.0, "text": "先週でも見てきました。",
             "words": [["先週", 10.0], ["でも", 11.2], ["見て", 12.0], ["きました。", 12.8]]},
            seg(15, 19, "来月の11日から運用できます。"),
            seg(19, 22, "来月15日から導入しましょう。"),
        ]

    def issue(self, i, wrong, guess, reason="聞き間違いの可能性"):
        return {"id": i, "wrong": wrong, "guess": guess, "reason": reason}

    def test_locate_time_uses_word_timestamps(self):
        self.assertEqual(t.locate_time(self.segs[0], "でも"), 11.2)
        self.assertEqual(t.locate_time(self.segs[1], "11日"), 15.0)  # 単語の時刻がなければ行の先頭
        self.assertEqual(t.fmt_ts_precise(3661.25), "01:01:01.2")

    def test_mark_context(self):
        self.assertEqual(t.mark_context("先週でも見てきました。", "でも"), "先週【でも】見てきました。")
        self.assertEqual(t.mark_context("あ" * 40 + "でも" + "い" * 40, "でも", 5), "…あああああ【でも】いいいいい…")

    def test_llm_never_changes_text_and_classifies(self):
        before = [dict(s) for s in self.segs]
        rows, dropped = t.issues_to_rows(self.segs, [self.issue(1, "でも", "デモを"), self.issue(3, "15日", "11日")])
        self.assertEqual(self.segs, before)
        self.assertEqual([(r["kind"], r["time"]) for r in rows], [("聞き間違い?", 11.2), ("数字の食い違い?", 19.0)])
        self.assertEqual(rows[0]["context"], "先週【でも】見てきました。")
        self.assertEqual(dropped, 0)

    def test_noise_dropped(self):
        segs = [seg(0, 1, "お皿にりんごを置く。ちょっと待って。")]
        rows, dropped = t.issues_to_rows(segs, [
            self.issue(1, "りんご", "リンゴ"),                      # 表記だけ
            self.issue(1, "皿", "お皿"),                            # 付け足し
            self.issue(1, "ちょっと", "少し", "口語的でより正式な表現"),  # 言い回し
            self.issue(1, "存在しない", "x"),                        # 行にない
        ])
        self.assertEqual(rows, [])
        self.assertEqual(dropped, 4)

    def test_noise_rules_on_diff_core(self):
        self.assertEqual(t.diff_core("入れだけでは", "入れただけでは"), ("", "た"))
        self.assertTrue(t.is_noise("多分解けます", "多分、解けます", "r"))        # 読点の付け足し
        self.assertTrue(t.is_noise("方法あるから", "方法があるから", "r"))        # 助詞の付け足し
        self.assertTrue(t.is_noise("先生や", "先生に", "聞き間違い"))             # 助詞の入れ替え
        self.assertFalse(t.is_noise("長和平均", "調和平均", "聞き間違い"))
        self.assertFalse(t.is_number_issue("三角図", "三角形"))
        self.assertTrue(t.is_number_issue("来月11日", "来月15日"))

    def test_style_word_kept_when_reason_says_mishearing(self):
        self.assertFalse(t.is_noise("サーボン", "サーバー", "音声認識の誤りで、より自然なのはサーバー"))

    def test_duplicates_merged(self):
        segs = [seg(0, 1, "違う量。"), seg(1, 2, "違う量。"), seg(2, 3, "違う量。")]
        rows, _ = t.issues_to_rows(segs, [self.issue(i, "違う", "異なる") for i in (1, 2, 3)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dup"], 2)

    def test_find_variants(self):
        segs = [seg(0, 1, "リンゴを2個。リンゴは赤い。"), seg(5, 6, "りんごを食べた。"),
                seg(9, 10, "インターフェースとインターフェス。"), seg(12, 13, "ペンギンとペン。いっぺん。")]
        rows = t.find_variants(segs)
        got = sorted((r["target"], r["candidate"], r["time"]) for r in rows)
        self.assertEqual(got, [("りんご", "リンゴ", 5), ("インターフェス", "インターフェース", 9)])
        self.assertIn("リンゴ×2", [r for r in rows if r["target"] == "りんご"][0]["note"])

    def test_collect_issues_uses_global_ids_and_drops_out_of_range(self):
        seen = []

        def ask(text):
            seen.append(text)
            first = int(text.split("\t")[0])
            return [self.issue(first, "x", "y"), self.issue(99, "x", "y")]
        issues = t.collect_issues(self.segs, ask, chunk=2)
        self.assertEqual(seen[1].split("\t")[0], "3")
        self.assertEqual([i["id"] for i in issues], [1, 3])

    def test_row_refs_become_timestamps(self):
        self.assertEqual(t.rows_to_times("2行と行3が矛盾。行9は無関係", self.segs),
                         "[00:00:15]と[00:00:19]が矛盾。行9は無関係")

    def test_remote_url_rejected(self):
        t.check_local_url("http://localhost:1234/v1")
        t.check_local_url("http://127.0.0.1:11434/v1")
        with self.assertRaises(SystemExit):
            t.check_local_url("https://api.example.com/v1")

    def test_llm_rows_cached_and_review_md(self):
        import tempfile
        from types import SimpleNamespace
        calls = []

        def ask(text):
            calls.append(text)
            return [self.issue(1, "でも", "デモを"), self.issue(2, "11日", "15日", "[行3]と食い違い")]
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(glossary=None, llm_model="m", work=Path(d), force=False)
            rows = t.llm_rows(self.segs, "a", args, None, ask=ask)
            t.llm_rows(self.segs, "a", args, None, ask=ask)
            self.assertEqual(len(calls), 1)
            t.write_review_md(rows, Path(d) / "r.md", "a", "m")
            md = (Path(d) / "r.md").read_text(encoding="utf-8")
            self.assertIn("| 00:00:11.2 | 聞き間違い? | でも | 先週【でも】見てきました。 | デモを |", md)
            self.assertIn("数字の食い違い?", md)
            self.assertIn("本文は書き換えていません", md)


class TermTest(unittest.TestCase):
    def test_extract_terms_respects_limit(self):
        terms = t.extract_terms("ニューラルネットワーク 勾配降下法 ニューラルネットワーク", 15)
        self.assertEqual(terms, ["ニューラルネットワーク"])


if __name__ == "__main__":
    unittest.main()
