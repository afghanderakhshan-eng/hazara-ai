# HAZARA-ASR-1 training and audit

[Open the T4 notebook](HAZARA_ASR_1_T4.ipynb) in a private Google Colab session. It checks out the audited training code at 0da9dcf, installs an isolated environment and runs synthetic tests before mounting Drive. Review that revision before granting access. No paid API is required. No HAZARA-ASR-1 weights or real error rates have been produced here.

## Private run

Use Python 3.11 or 3.12, a Tesla T4 (16 GB nominal VRAM), a CUDA 12.6 compatible driver, about 12 GB system RAM, 20 GB free local disk and 15 GB free private Drive space. These are planning estimates. Three Whisper-small optimizer checkpoints plus a temporary fourth and final export can consume most of a free Drive quota.

1. Accept the [Mozilla terms](https://mozilladatacollective.com/datasets/cmxnvmivn00az07o0kjdd61d7) and verify Common Voice Scripted Speech 28.0, Hazargi (haz), CC0. Supply the SHA-256 of that exact release from a trusted source. If unavailable, compute it on an independently verified complete copy. A self-computed digest checks subsequent transfers only. The code cannot infer release identity from arbitrary TSV files.
2. Use a temporary direct HTTPS URL in the hidden prompt or copy the complete archive to MyDrive/HAZARA-private/cv28-haz.tar.gz. Browser-only authorization may require the latter. Rerun with a refreshed link after expiry. Valid ranges append to the private .part file. A full response restarts transfer. SHA-256, gzip footer and tar structure are checked before use. Keep a separate backup.
3. Review retained clip and speaker counts. Missing audio or an empty split stops preparation. Listen privately and have Hazaragi speakers check fidelity before deployment. Community validation alone cannot establish transcription accuracy.
4. Rerun with the same code, base model, private data and output folder after disconnects. Local features are rebuilt. The newest marked checkpoint with required nonempty state files is selected. This detects incomplete saves but cannot guarantee recovery from silent disk corruption. Only load your own trusted checkpoints. Use a new folder for changed inputs.

For an already verified extraction on a CUDA machine run from the repository root with the matching PyTorch installed first.

```sh
python -m pip install -r training/requirements.txt
python -m unittest discover -s training -v
python training/prepare_common_voice_haz.py /private/haz --accept-cc0-and-terms
python training/train_hazaragi_whisper.py /private/haz/hazara_manifest.csv --out /private/asr-run
```

Keep clips, speaker identifiers, manifests, caches, logs and weights outside Git and shared folders. Never identify speakers or use recordings for voice cloning. Do not share notebook outputs. Delete the disposable runtime after use.

## Protocol

- Retain official test, then dev, then train. Exclude later repeated speaker IDs across splits and byte-identical recordings. This cannot detect different IDs for one person or re-encoded copies. Report exclusions. Use research/asr_audit.py for aggregate official split overlap, including prompts. Repeated sentences can inflate performance.
- Train multilingual Whisper-small with the Persian transcription prompt because Whisper lacks a dedicated haz token. Preserve original Persian-script Hazaragi, including punctuation, spelling and joiners. No translation or conversion to standard Persian. Decode mono 16 kHz, reject clips beyond 30 seconds and overlong targets.
- Use FP16, one clip per microbatch, 16-step accumulation, gradient checkpointing and local disk-backed features. Validate and save every 25 optimizer steps and at the end. Select minimum validation WER. Fix hyperparameters before test access.
- Compare baseline.json and heldout.json on identical ordered test references using the same generation settings. Each rate is total substitutions plus insertions plus deletions divided by total reference units across utterances. Multiply by 100 for percent. Jiwer 3.1 defaults use whitespace-delimited words and Unicode characters including internal spaces for CER, with edge whitespace stripped. No script folding. Rates may exceed 100%. Report counts and test speaker support. Do not tune on either test score.
- The [Mozilla datasheet](https://mozilladatacollective.com/datasets/cmxnvmivn00az07o0kjdd61d7) reports 8,325 clips from nine speakers, including 8,319 validated clips (10.52 hours). Only 1,355 are in the official splits. The notebook checks the published archive size (183,699,916 bytes) and raw train/dev/test counts (823/86/446) before filtering. These are metadata checks. The actual archive has not yet been examined. Generalization to spontaneous speech or music requires separate licensed evaluation.

## Audit scope and evidence

Base commit 214eac3 contained two training scripts and no tracked notebooks. Existing research tools cover text staging, review, archive analysis and split audits. Their normalization is excluded from training targets. Static checks covered inline JavaScript in 60 HTML files, the service worker and JSON parsing. Browser behavior was not exercised. Historical pages and research scripts remain unchanged.

The original exclusive manifest write prevented reruns, assertions could disappear under optimization, feature mapping used an in-memory dataset and training always started fresh. The updated pipeline addresses these and saves paired aggregate metrics. Synthetic tests cover HTTP range handling, corruption, unsafe paths, filtering, scoring and checkpoint selection. A separate Python 3.12 CPU smoke run used torch 2.7.1, a randomly initialized miniature Whisper, public tokenizer files and three generated tones. It completed one optimizer step, reloaded that completed checkpoint and exported matching tensors. Live Mozilla transfers, a mid-run Colab disconnect, full-model memory use and actual CV28 results still require private GPU validation.
