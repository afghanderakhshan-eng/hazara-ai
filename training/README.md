# HAZARA-ASR-1 training

Status: recipe only; no trained checkpoint yet. Python 3.11, CUDA GPU, local private dataset. Install CUDA-compatible PyTorch first, then `pip install -r training/requirements.txt`.

Download Common Voice 28 haz from https://mozilladatacollective.com/datasets/cmxnvmivn00az07o0kjdd61d7 after accepting terms. Extract privately. Never commit or redistribute clips or identify speakers. No voice cloning.

Run `python training/prepare_common_voice_haz.py /path/to/haz --accept-cc0-and-terms` then `python training/train_hazaragi_whisper.py /path/to/haz/hazara_manifest.csv --out hazara-asr-1`. Keep output and data outside public repository. Community validation is not independent transcript verification. Official splits contain 823/86/446 clips before filtering; only nine speakers in full corpus. Do not claim coverage of music or spontaneous speech. Evaluate baseline and trained WER/CER on fixed held-out data, and separately on licensed spontaneous speech and music before deployment. Do not tune on test results. Dependency combination and GPU execution remain untested.
