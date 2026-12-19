"""Prepare an extracted Common Voice haz directory locally; never publish clips."""
import argparse,csv,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("root",type=Path,help="Extracted haz directory containing clips and train/dev/test TSV")
p.add_argument("--accept-cc0-and-terms",action="store_true",required=True)
a=p.parse_args()
root=a.root.resolve()
assert root.name=="haz","Expected Hazaragi locale directory"
out=root/"hazara_manifest.csv"
rows=[]; speakers={}; hashes=set(); counts={}
for name,split in [("test","test"),("dev","validation"),("train","train")]:
    counts[split]=0
    with (root/(name+".tsv")).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r.get("locale") not in ("haz",None,""): continue
            speaker=r.get("client_id","").strip()
            text=r.get("sentence","").strip()
            if not speaker or not text: continue
            if speakers.get(speaker,split)!=split: continue
            clip=(root/"clips"/r["path"]).resolve()
            if not clip.is_relative_to(root/"clips") or not clip.is_file(): continue
            digest=hashlib.sha256(clip.read_bytes()).hexdigest()
            if digest in hashes: continue
            hashes.add(digest); speakers[speaker]=split
            rows.append(dict(audio=str(clip.relative_to(root)),text=text,speaker=hashlib.sha256(speaker.encode()).hexdigest(),split=split,license="CC0-1.0",reviewed="true"))
            counts[split]+=1
assert all(counts.values()),"Missing usable official split; do not fabricate evaluation"
with out.open("x",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(counts));print(out)
# reviewed means Common Voice community validated, not independent linguistic verification.
