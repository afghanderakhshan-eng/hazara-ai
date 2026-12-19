"""Train a private Hazaragi Whisper checkpoint from licensed, human-reviewed audio.
CSV columns: audio,text,speaker,split,license,reviewed (true).
Run on a CUDA machine, not GitHub Pages. No upload.
"""
import argparse,csv,os
from pathlib import Path
import torch
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from math import gcd
from datasets import Dataset
from transformers import WhisperProcessor,WhisperForConditionalGeneration,Seq2SeqTrainer,Seq2SeqTrainingArguments
import jiwer

p=argparse.ArgumentParser()
p.add_argument("manifest")
p.add_argument("--out",default="hazara-whisper")
p.add_argument("--base",default="openai/whisper-small")
a=p.parse_args()
if not torch.cuda.is_available(): raise SystemExit("CUDA GPU required for this recipe")
rows=list(csv.DictReader(open(a.manifest,encoding="utf-8-sig")))
groups={s:[] for s in ("train","validation","test")}
speakers={}; seen=set()
import hashlib
for r in rows:
    assert r["reviewed"].lower()=="true" and r["license"] in ("CC0-1.0","CC-BY-4.0","CC-BY-SA-4.0"), "Review/license required"
    assert r["speaker"].strip() and r["text"].strip()
    s=r["split"]; assert s in groups
    assert speakers.setdefault(r["speaker"],s)==s,"Speaker leakage"
    path=Path(a.manifest).resolve().parent/r["audio"]
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest not in seen,"Duplicate audio"
    seen.add(digest)
    groups[s].append({"audio":str(path),"text":r["text"]})
assert all(groups.values()),"All three splits required"
proc=WhisperProcessor.from_pretrained(a.base,language="Persian",task="transcribe")
model=WhisperForConditionalGeneration.from_pretrained(a.base)
model.generation_config.language="fa"
model.generation_config.task="transcribe"
model.generation_config.forced_decoder_ids=None
def prep(r):
    x,sr=sf.read(r["audio"],dtype="float32",always_2d=True)
    x=x.mean(axis=1)
    assert 0<len(x)<=30*sr and np.isfinite(x).all(),"Invalid audio or >30 seconds"
    g=gcd(sr,16000)
    x=resample_poly(x,16000//g,sr//g)
    labels=proc.tokenizer(r["text"]).input_ids
    assert len(labels)<=448,"Transcript too long"
    return {"input_features":proc.feature_extractor(x,sampling_rate=16000).input_features[0],"labels":labels}
ds={s:Dataset.from_list(v).map(prep,remove_columns=["audio","text"]) for s,v in groups.items()}
def collate(items):
    b=proc.feature_extractor.pad([{"input_features":i["input_features"]} for i in items],return_tensors="pt")
    t=proc.tokenizer.pad([{"input_ids":i["labels"]} for i in items],return_tensors="pt")
    y=t.input_ids.masked_fill(t.attention_mask.ne(1),-100)
    if (y[:,0]==model.config.decoder_start_token_id).all(): y=y[:,1:]
    b["labels"]=y
    return b
def metrics(pred):
    ids=pred.label_ids.copy();ids[ids==-100]=proc.tokenizer.pad_token_id
    ref=proc.tokenizer.batch_decode(ids,skip_special_tokens=True)
    hyp=proc.tokenizer.batch_decode(pred.predictions,skip_special_tokens=True)
    return {"wer":jiwer.wer(ref,hyp),"cer":jiwer.cer(ref,hyp)}
args=Seq2SeqTrainingArguments(output_dir=a.out,per_device_train_batch_size=2,per_device_eval_batch_size=2,gradient_accumulation_steps=8,learning_rate=1e-5,num_train_epochs=3,fp16=True,gradient_checkpointing=True,eval_strategy="epoch",save_strategy="epoch",load_best_model_at_end=True,metric_for_best_model="wer",greater_is_better=False,predict_with_generate=True,generation_max_length=448,report_to=[],seed=42)
model.config.use_cache=False
trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=ds["train"],eval_dataset=ds["validation"],data_collator=collate,compute_metrics=metrics,processing_class=proc)
print("Baseline:",trainer.evaluate(ds["test"],metric_key_prefix="baseline"))
trainer.train()
print("Held-out:",trainer.evaluate(ds["test"],metric_key_prefix="test"))
trainer.save_model(a.out);proc.save_pretrained(a.out)
