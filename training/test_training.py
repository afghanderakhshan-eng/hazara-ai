import csv, io, tarfile, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from ingest import download, unpack, sha
from prepare_common_voice_haz import prepare
from protocol import score, latest


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.file = self.d / "cv.gz"
        self.file.write_bytes(b"abcdef")
        self.digest = sha(self.file)
        self.file.rename(self.d / "source")

    def transfer(self, status, data, span):
        part = self.file.with_suffix(".part")
        part.write_bytes(b"abc")
        r = io.BytesIO(data)
        r.status = status
        r.headers = {"Content-Range": span}
        r.geturl = lambda: "https://example.com/"
        with patch("ingest.urlopen", return_value=r) as get:
            download(r.geturl(), self.file, self.digest)
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(sha(self.file), self.digest)

    def test_resume(self):
        self.transfer(206, b"def", "bytes 3-5/6")

    def test_restart(self):
        self.transfer(200, b"abcdef", "")

    def test_bad_range(self):
        with self.assertRaises(ValueError):
            self.transfer(206, b"def", "bytes 0-2/6")

    def test_bad_digest(self):
        with self.assertRaises(ValueError):
            self.transfer(200, b"xyz", "")
        self.assertFalse(self.file.exists())

    def archive(self, unsafe=False):
        with tarfile.open(self.file, "w:gz") as t:

            def put(name, data):
                m = tarfile.TarInfo(name)
                m.size = len(data)
                t.addfile(m, io.BytesIO(data))

            if unsafe:
                put("../escape", b"x")
            for i, s in enumerate(("train", "dev", "test")):
                rows = f"client_id\tpath\tsentence\n{i}\t{i}.mp3\tمه‌ یک\n"
                if not i:
                    rows += "2\t3.mp3\tx\n4\t2.mp3\ty\n"
                put("cv-corpus-28.0/haz/" + s + ".tsv", rows.encode())
            for i in range(4):
                put(f"cv-corpus-28.0/haz/clips/{i}.mp3", bytes([i]))

    def test_manifest(self):
        self.archive()
        root = unpack(self.file, self.d)
        prepare(root)
        with prepare(root).open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["split"] for r in rows], ["test", "validation", "train"])
        self.assertEqual(len({r["speaker"] for r in rows}), 3)
        self.assertEqual(rows[0]["text"], "مه‌ یک")

    def test_traversal(self):
        self.archive(True)
        with self.assertRaises(ValueError):
            unpack(self.file, self.d)

    def test_crc(self):
        self.archive()
        self.file.write_bytes(self.file.read_bytes()[:-4])
        with self.assertRaises(EOFError):
            unpack(self.file, self.d)

    def test_scores(self):
        r = score(["یک دو", "سه"], ["یک", "سه"])
        self.assertAlmostEqual(r["wer"], 1 / 3)
        self.assertAlmostEqual(r["cer"], 3 / 7)
        self.assertGreater(score(["ي"], ["ی"])["cer"], 0)

    def test_partial_checkpoint(self):
        for i in (9, 10, 11):
            p = self.d / f"checkpoint-{i}"
            p.mkdir()
            for f in (
                "trainer_state.json",
                "model.safetensors",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
                "complete.json",
            ):
                if i != 11 or f != "optimizer.pt":
                    (p / f).write_text("{}")
        self.assertEqual(latest(self.d), str(self.d / "checkpoint-10"))
