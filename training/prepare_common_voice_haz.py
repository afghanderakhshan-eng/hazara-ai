"""Prepare private official splits with test > validation > train precedence."""

import argparse, csv, hashlib, json
from collections import Counter
from pathlib import Path
from ingest import sha


def prepare(root):
    root = root.resolve()
    if root.name != "haz" or (root / "clips").is_symlink():
        raise ValueError("Expected private haz directory")
    rows = []
    speakers = {}
    hashes = set()
    counts = {}
    for name, split in [("test", "test"), ("dev", "validation"), ("train", "train")]:
        stats = Counter()
        with (root / (name + ".tsv")).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            if not {"client_id", "sentence", "path"} <= set(reader.fieldnames or []):
                raise ValueError("Invalid TSV")
            for r in reader:
                speaker = (r.get("client_id") or "").strip()
                text = r.get("sentence") or ""
                file = r.get("path") or ""
                if (
                    not speaker
                    or not text.strip()
                    or r.get("locale") not in ("haz", None, "")
                ):
                    stats["invalid"] += 1
                    continue
                clip = root / "clips" / file
                if Path(file).name != file or clip.is_symlink() or not clip.is_file():
                    raise ValueError("Missing or unsafe clip")
                digest = sha(clip)
                if digest in hashes:
                    stats["duplicate"] += 1
                    continue
                if speakers.get(speaker, split) != split:
                    stats["overlap"] += 1
                    continue
                hashes.add(digest)
                speakers[speaker] = split
                rows.append(
                    dict(
                        audio=str(clip.relative_to(root)),
                        text=text,
                        speaker=hashlib.sha256(speaker.encode()).hexdigest(),
                        split=split,
                        license="CC0-1.0",
                        reviewed="true",
                    )
                )
                stats["clips"] += 1
        stats["speakers"] = list(speakers.values()).count(split)
        counts[split] = dict(stats)
        if not stats["clips"]:
            raise ValueError(f"No usable {split} clips")
    out = root / "hazara_manifest.csv"
    with out.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if out.exists() and out.read_bytes() != out.with_suffix(".tmp").read_bytes():
        raise FileExistsError("Manifest changed. Use a fresh extraction.")
    out.with_suffix(".tmp").replace(out)
    print(json.dumps(counts))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--accept-cc0-and-terms", action="store_true", required=True)
    print(prepare(p.parse_args().root))
