import json
from pathlib import Path
import jiwer


def score(ref, hyp):
    if not ref or len(ref) != len(hyp) or any(not x.strip() for x in ref):
        raise ValueError("Invalid evaluation pairs")
    result = {"utterances": len(ref)}
    for key, fn in [("wer", jiwer.process_words), ("cer", jiwer.process_characters)]:
        m = fn(ref, hyp)
        result[key] = getattr(m, key)
        result[key + "_counts"] = {
            k: getattr(m, k)
            for k in ("hits", "substitutions", "deletions", "insertions")
        }
    return result


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2))
    tmp.replace(path)


def latest(out):
    candidates = []
    for path in Path(out).glob("checkpoint-*"):
        if not path.name[11:].isdigit():
            continue
        if all(
            (path / f).is_file() and (path / f).stat().st_size
            for f in (
                "complete.json",
                "trainer_state.json",
                "model.safetensors",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
            )
        ):
            candidates.append(path)
    return str(max(candidates, key=lambda p: int(p.name[11:]))) if candidates else None
