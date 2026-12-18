"""Audit extracted Common Voice data locally. Never publish recordings or manifests.
Usage: python asr_audit.py /path/to/extracted/haz
"""
import argparse
import csv
import json
from pathlib import Path
from itertools import combinations

def audit(root):
    groups = {}
    report = {}
    for split in ("train", "dev", "test"):
        speakers, paths, sentences = set(), set(), set()
        invalid = duplicates = count = 0
        with (root / (split + ".tsv")).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if not {"client_id","path","sentence"}.issubset(reader.fieldnames or []):
                raise ValueError("Missing required TSV columns")
            for row in reader:
                speaker, name, sentence = (row.get(k) or "" for k in ("client_id","path","sentence"))
                if not speaker or not sentence.strip() or not name or Path(name).name != name or not name.endswith(".mp3") or not (root/"clips"/name).is_file():
                    invalid += 1
                    continue
                if name in paths:
                    duplicates += 1
                    continue
                count += 1
                speakers.add(speaker)
                paths.add(name)
                sentences.add(" ".join(sentence.split()))
        groups[split] = (speakers, paths, sentences)
        report[split] = dict(clips=count, speakers=len(speakers), sentences=len(sentences), invalid=invalid, duplicates=duplicates)
    overlaps = {}
    for a,b in combinations(groups,2):
        overlaps[a+"_"+b] = dict(zip(("speakers","clips","sentences"),(len(x&y) for x,y in zip(groups[a],groups[b]))))
    passed = all(r["clips"] and not r["invalid"] and not r["duplicates"] for r in report.values()) and all(not r["speakers"] and not r["clips"] for r in overlaps.values())
    return dict(splits=report, overlaps=overlaps, structural_pass=bool(passed), audio_decode_verified=False)
if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    result=audit(args.root)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result["structural_pass"] else 1)
