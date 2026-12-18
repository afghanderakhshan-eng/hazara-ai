"""Synthetic fixtures only; never use these as linguistic training data."""
import unittest, tempfile, subprocess, sys, sqlite3, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
class Pipeline(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); db=root/"stage.db"; src=root/"input.tsv"
            def run(script,*args,ok=True):
                r=subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],capture_output=True,text=True)
                self.assertEqual(r.returncode==0,ok,r.stderr)
                return r.stdout
            def ingest(ref,license,body):
                src.write_text(body,encoding="utf-8")
                return json.loads(run("prepare_corpus.py",src,db,"--reference",ref,"--region","synthetic","--license",license))
            c=ingest("fixture-A","CC0-1.0","alpha\tone\nalpha\tone\ninvalid\n")
            self.assertEqual((c["added"],c["duplicate"],c["rejected"]),(1,1,1))
            ingest("fixture-B","CC-BY-4.0","beta\ttwo\n")
            ingest("fixture-C","unknown","gamma\tthree\n")
            out=root/"export"
            run("review_export.py",db,"export","--output",out,ok=False)
            with sqlite3.connect(db) as con:
                ids=dict(con.execute("SELECT reference,id FROM staging"))
            for ref in ("fixture-A","fixture-B","fixture-C"):
                run("review_export.py",db,"approve",ids[ref],"--reviewer","synthetic-test","--verified",ok=ref!="fixture-C")
            run("review_export.py",db,"export","--output",out)
            train=[json.loads(x) for x in (out/"train.jsonl").read_text().splitlines()]
            ev=[json.loads(x) for x in (out/"eval.jsonl").read_text().splitlines()]
            self.assertEqual(len(train)+len(ev),2)
            self.assertFalse({r["reference"] for r in train}&{r["reference"] for r in ev})
            self.assertFalse({r["source"] for r in train}&{r["source"] for r in ev})
            run("review_export.py",db,"revoke",ids["fixture-A"])
            run("review_export.py",db,"export","--output",root/"second",ok=False)
if __name__=="__main__":
    unittest.main()
