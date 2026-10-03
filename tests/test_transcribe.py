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


class TermTest(unittest.TestCase):
    def test_extract_terms_respects_limit(self):
        terms = t.extract_terms("ニューラルネットワーク 勾配降下法 ニューラルネットワーク", 15)
        self.assertEqual(terms, ["ニューラルネットワーク"])


if __name__ == "__main__":
    unittest.main()
