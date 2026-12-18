"""Stage parallel Hazaragi/Persian TSV without asserting linguistic validity.
Python 3 standard library. Usage:
python prepare_corpus.py input.tsv staging.sqlite --reference "source identifier" --region "unknown" --license unknown
"""
import argparse
import csv
import hashlib
import json
import sqlite3
import unicodedata

def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).translate(str.maketrans("يىك", "ییک")).split())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("database")
    p.add_argument("--reference", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--license", default="unknown")
    a = p.parse_args()
    if not a.reference.strip() or not a.region.strip():
        p.error("Reference and region must not be empty")
    counts = dict(added=0, duplicate=0, rejected=0)
    with sqlite3.connect(a.database) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS staging (
            id TEXT PRIMARY KEY, source TEXT NOT NULL, target TEXT NOT NULL,
            reference TEXT NOT NULL, region TEXT NOT NULL, license TEXT NOT NULL,
            reviewed INTEGER NOT NULL DEFAULT 0 CHECK(reviewed=0))""")
        with open(a.input, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) != 2 or not all(normalize(x) for x in row) or any(len(x)>500 for x in row):
                    counts["rejected"] += 1
                    continue
                source, target = (x.strip() for x in row)
                key = hashlib.sha256(json.dumps([normalize(source), normalize(target), a.reference, a.region, a.license], ensure_ascii=False).encode()).hexdigest()
                cur = db.execute("INSERT OR IGNORE INTO staging VALUES (?,?,?,?,?,?,0)",
                    (key, source, target, a.reference, a.region, a.license))
                counts["added" if cur.rowcount else "duplicate"] += 1
        counts["staged_total"] = db.execute("SELECT count(*) FROM staging").fetchone()[0]
    counts["training_approved"] = 0
    print(json.dumps(counts, ensure_ascii=False))

if __name__ == "__main__":
    main()
