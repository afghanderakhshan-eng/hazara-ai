"""Train a private Hazaragi Whisper checkpoint from licensed, human-reviewed audio.
CSV columns: audio,text,speaker,split,license,reviewed (true).
Run on a CUDA machine, not GitHub Pages. No upload.
"""

import hashlib
import argparse, csv
from pathlib import Path
import torch
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from math import gcd
from datasets import Dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from transformers import TrainerCallback
from protocol import score, latest, write
from ingest import sha
import json, tempfile

p = argparse.ArgumentParser()
p.add_argument("manifest")
p.add_argument("--out", default="hazara-whisper")
p.add_argument(
    "--cpu-smoke", action="store_true", help="One CPU step for synthetic tests only"
)
p.add_argument("--base", default="openai/whisper-small")
a = p.parse_args()
if not a.cpu_smoke and not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required for this recipe")
manifest = Path(a.manifest).resolve()
with manifest.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
identity = hashlib.sha256(manifest.read_bytes())
groups = {s: [] for s in ("train", "validation", "test")}
speakers = {}
seen = set()
for r in rows:
    if not (
        r["reviewed"].lower() == "true"
        and r["license"] in ("CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0")
    ):
        raise ValueError("Review/license required")
    r["speaker"] = r["speaker"].strip()
    if not r["speaker"] or not r["text"].strip():
        raise ValueError("Missing speaker/text")
    s = r["split"]
    if s not in groups:
        raise ValueError("Invalid split")
    if speakers.setdefault(r["speaker"], s) != s:
        raise ValueError("Speaker leakage")
    path = (manifest.parent / r["audio"]).resolve()
    if not path.is_relative_to(manifest.parent):
        raise ValueError("Unsafe audio path")
    digest = sha(path)
    identity.update(digest.encode())
    if digest in seen:
        raise ValueError("Duplicate audio")
    seen.add(digest)
    groups[s].append({"audio": str(path), "text": r["text"]})
if not all(groups.values()):
    raise ValueError("All three splits required")
proc = WhisperProcessor.from_pretrained(a.base, language="Persian", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(a.base)
model.generation_config.language = "fa"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None


def prep(r):
    x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if not (0 < len(x) <= 30 * sr and np.isfinite(x).all()):
        raise ValueError("Invalid audio or >30 seconds")
    g = gcd(sr, 16000)
    x = resample_poly(x, 16000 // g, sr // g)
    labels = proc.tokenizer(r["text"]).input_ids
    if len(labels) > model.config.max_target_positions:
        raise ValueError("Transcript too long")
    features = proc.feature_extractor(
        x, sampling_rate=16000, return_attention_mask=True
    )
    return {
        "input_features": features.input_features[0],
        "attention_mask": features.attention_mask[0],
        "labels": labels,
    }


cache = tempfile.TemporaryDirectory()
ds = {
    s: Dataset.from_list(v)
    .map(
        prep,
        cache_file_name=str(Path(cache.name) / (s + ".arrow")),
        writer_batch_size=8,
        remove_columns=["audio", "text"],
    )
    .with_format("numpy")
    for s, v in groups.items()
}


def collate(items):
    b = {
        key: torch.from_numpy(np.stack([i[key] for i in items]))
        for key in ("input_features", "attention_mask")
    }
    t = proc.tokenizer.pad(
        [{"input_ids": i["labels"].tolist()} for i in items], return_tensors="pt"
    )
    y = t.input_ids.masked_fill(t.attention_mask.ne(1), -100)
    if (y[:, 0] == model.config.decoder_start_token_id).all():
        y = y[:, 1:]
    b["labels"] = y
    return b


def decode(ids):
    return proc.tokenizer.batch_decode(
        np.where(ids == -100, proc.tokenizer.pad_token_id, ids),
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def metrics(pred):
    return {"wer": score(decode(pred.label_ids), decode(pred.predictions))["wer"]}


out = Path(a.out).resolve()
out.mkdir(exist_ok=True, parents=True)
run = dict(
    dataset=identity.hexdigest(),
    base=a.base,
    revision=model.config._commit_hash,
    smoke=a.cpu_smoke,
    recipe=sha(Path(__file__)),
)
meta = out / "run.json"
if meta.exists():
    if json.loads(meta.read_text()) != run:
        raise ValueError("Run changed. Choose a new output directory.")
elif any(out.iterdir()):
    raise ValueError("Unrecognized output directory")
else:
    write(meta, run)


class Complete(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == state.max_steps:
            control.should_evaluate = True
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        write(
            out / f"checkpoint-{state.global_step}" / "complete.json",
            {"step": state.global_step},
        )


args = Seq2SeqTrainingArguments(
    output_dir=str(out),
    per_device_train_batch_size=1,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=1 if a.cpu_smoke else 16,
    learning_rate=1e-5,
    num_train_epochs=3,
    max_steps=1 if a.cpu_smoke else -1,
    use_cpu=a.cpu_smoke,
    fp16=not a.cpu_smoke,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    eval_strategy="steps",
    eval_steps=1 if a.cpu_smoke else 25,
    save_strategy="steps",
    save_steps=1 if a.cpu_smoke else 25,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    predict_with_generate=True,
    generation_max_length=model.config.max_target_positions,
    report_to=[],
    seed=42,
    dataloader_num_workers=0,
)
model.config.use_cache = False
model.generation_config.use_cache = True
trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    data_collator=collate,
    compute_metrics=metrics,
    processing_class=proc,
    callbacks=[Complete()],
)


def evaluate(name):
    pred = trainer.predict(ds["test"])
    result = score([r["text"] for r in groups["test"]], decode(pred.predictions))
    write(out / (name + ".json"), result)
    print(name, "saved privately")


if not (out / "baseline.json").exists():
    evaluate("baseline")
checkpoint = latest(out)
if checkpoint:
    print("Resuming", Path(checkpoint).name)
trainer.train(resume_from_checkpoint=checkpoint)
evaluate("heldout")
model.config.use_cache = True
trainer.save_model(str(out / "final"))
proc.save_pretrained(out / "final")
