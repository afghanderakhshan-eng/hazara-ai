"""Review staged corpus and export source-disjoint JSONL. Python 3 stdlib.
Review: python review_export.py staging.sqlite approve ID --reviewer NAME
Export: python review_export.py staging.sqlite export --output datasets
Approval requires reviewer to verify linguistic accuracy and actual rights.
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

ALLOWED = {"CC0-1.0", "CC-BY-4.0"}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database")
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("approve")
    a.add_argument("id")
    a.add_argument("--reviewer", required=True)
    a.add_argument("--verified", action="store_true", required=True)
    r = sub.add_parser("revoke")
    r.add_argument("id")
    e = sub.add_parser("export")
    e.add_argument("--output", required=True)
    sub.add_parser("list")
    args = p.parse_args()
    with sqlite3.connect(args.database) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY REFERENCES staging(id), reviewer TEXT NOT NULL)")
        if args.action == "list":
            for row in db.execute("SELECT id,source,target,reference,region,license FROM staging"):
                print(json.dumps(row, ensure_ascii=False))
        elif args.action == "approve":
            row = db.execute("SELECT license FROM staging WHERE id=?", (args.id,)).fetchone()
            if not row or row[0] not in ALLOWED or not args.reviewer.strip():
                p.error("Unknown record, unapproved license, or missing reviewer")
            db.execute("INSERT OR REPLACE INTO approvals VALUES (?,?)", (args.id,args.reviewer.strip()))
        elif args.action == "revoke":
            db.execute("DELETE FROM approvals WHERE id=?", (args.id,))
        else:
            rows = list(db.execute("SELECT s.source,s.target,s.reference,s.region,s.license,a.reviewer FROM staging s JOIN approvals a ON s.id=a.id ORDER BY s.id"))
            rows = [r for r in rows if r[4] in ALLOWED]
            refs = sorted({r[2] for r in rows}, key=lambda x: (hashlib.sha256(x.encode()).hexdigest(),x))
            if len(refs)<2:
                p.error("At least two distinct verified source identifiers required")
            held = set(refs[:max(1,len(refs)//5)])
            from prepare_corpus import normalize
            eval_rows = [r for r in rows if r[2] in held]
            held_text = {normalize(r[0]) for r in eval_rows}
            train_rows = [r for r in rows if r[2] not in held and normalize(r[0]) not in held_text]
            if not train_rows or not eval_rows:
                p.error("Empty split after leakage filtering")
            out = Path(args.output)
            out.mkdir(parents=True,exist_ok=False)
            for name, group in (("train",train_rows),("eval",eval_rows)):
                seen=set()
                with (out/(name+".jsonl")).open("w",encoding="utf-8") as f:
                    for row in group:
                        key=(normalize(row[0]),normalize(row[1]))
                        if key in seen: continue
                        seen.add(key)
                        f.write(json.dumps(dict(zip(("source","target","reference","region","license","reviewer"),row)),ensure_ascii=False)+"\n")
                print(name,len(seen))
if __name__ == "__main__":
    main()
