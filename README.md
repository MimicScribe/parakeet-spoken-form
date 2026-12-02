# parakeet-spoken-form

A spoken-form Core ML fine-tune of [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) that writes English numbers, currencies, dates, times, and symbols as the words the speaker said.

- "I'll be there at four fifteen" stays "four fifteen", not `4:15` or `415`.
- "One two seven point zero point zero point one" stays as spoken, not `127.0.0.1`.
- "A hundred and first" stays "a hundred and first", not `101st`; "twelve fifty three" stays "twelve fifty three", not `1,253`.

**Current weights (2026-11-30):** [`MimicScribe/parakeet-ultra-spoken-coreml`](https://huggingface.co/MimicScribe/parakeet-ultra-spoken-coreml) at revision `e2061ca242a3b59960ebb615041217ec6c69e4f1` (top-4 Conformer encoder layers in native FP16 + prediction decoder + joint network).

## Why spoken form

Parakeet (`nvidia/parakeet-tdt-0.6b-v3` and its Parakeet Ultra post-training) applies implicit inverse text normalization (ITN) per decoding window. Because overlapping streaming windows see different surrounding context, the two sides of a window boundary frequently normalize the same spoken span differently:

```text
Stock Parakeet Ultra (overlapping windows disagree on surface form):
  Window 1: "...we'll meet at four fifteen tomorrow..."
  Window 2: "...meet at 4:15 tomorrow morning..."        -> merge misalignment / split span

Spoken-form fine-tune (both windows emit the same tokens):
  Window 1: "...we'll meet at four fifteen tomorrow..."
  Window 2: "...meet at four fifteen tomorrow morning..." -> exact token overlap
```

That surface-form variance across window boundaries (`101st` vs. `one hundred first`, `1,253` vs. `twelve fifty three`, `2020` vs. `twenty twenty`) breaks token alignment in corrective or precise window merging, causing split numbers, duplicated phrases, or dropped words. Converting digits back to words after decoding does not fix the root problem: post-hoc verbalizers guess spoken readings (`1,300` becomes *"one thousand three hundred"* even when the speaker said *"thirteen hundred"*) and cannot repair a figure already mangled across a seam. Fine-tuning English output into consistent spoken form gives both sides of every window overlap the same token stream while preserving the exact words spoken.

## What changed in the weights

- **Language scope:** English emits all-spoken form (no digits or numeric punctuation/currency symbols); all 24 other Parakeet languages stay at stock behavior.
- **Modified Core ML components:** Fine-tuned Conformer encoder layers `20–23` (exported in native FP16, updating `Encoder.mlmodelc/model.mil` and `weights/weight.bin`), the prediction decoder (`Decoder.mlmodelc/weights/weight.bin`), and the joint network weights (`JointDecisionv3.mlmodelc/weights/weight.bin`, paired with its unmodified `JointDecisionv3.mlmodelc/model.mil` program).
- **Frozen base:** Encoder layers `0–19`, the mel-spectrogram preprocessor, and the tokenizer remain unmodified INT8 weights from [`FluidInference/parakeet-ultra-coreml`](https://huggingface.co/FluidInference/parakeet-ultra-coreml), making the bundle a drop-in replacement for [`FluidAudio`](https://github.com/FluidInference/FluidAudio).
- **Why FP16 top-4 encoder layers:** Quantizing the fine-tuned top encoder layers back to INT8 caused token timing instability under steady background noise on Apple Neural Engine. Keeping layers `20–23` in native FP16 resolves the noise collapse and improves Neural Engine throughput (`52.9× → 63.9×` realtime across 46 unseen AMI meetings, 28.5 h audio, on M1 Max ANE).

### Bundle layout (`730.2 MB` / `696.4 MiB`, 20 files)

| Component | Approx. size | Status vs. stock Ultra |
|---|---:|---|
| `Encoder.mlmodelc/` | ~693.1 MB | Layers `0–19` frozen INT8; layers `20–23` fine-tuned native FP16 |
| `Decoder.mlmodelc/` | ~23.6 MB | Fine-tuned prediction decoder weights |
| `JointDecisionv3.mlmodelc/` | ~12.7 MB | Fine-tuned joint weights; unmodified `model.mil` |
| `Preprocessor.mlmodelc/` | ~0.5 MB | Unmodified |
| `config.json`, `parakeet_vocab.json`, `parakeet_v3_vocab.json` | ~0.3 MB | Unmodified |

## Quick start (Core ML / FluidAudio)

Download the pinned Core ML bundle on Apple Silicon (macOS / iOS with Neural Engine):

```bash
huggingface-cli download MimicScribe/parakeet-ultra-spoken-coreml \
  --revision e2061ca242a3b59960ebb615041217ec6c69e4f1 \
  --local-dir ./parakeet-tdt-0.6b-v3-coreml

python3 eval/verify_bundle.py ./parakeet-tdt-0.6b-v3-coreml
```

Load it with [`FluidAudio`](https://github.com/FluidInference/FluidAudio) (`AsrModels.load(from:version:.v3)` resolves `directory.deletingLastPathComponent()/parakeet-tdt-0.6b-v3-coreml`):

```swift
import FluidAudio

let models = try await AsrModels.load(from: modelDir, version: .v3)
let manager = AsrManager(models: models)
var state = try TdtDecoderState()
let result = try await manager.transcribe(audioURL, decoderState: &state)
print(result.text)
```

First-launch Core ML compilation on an empty Neural Engine cache takes `~27 s` once per model revision (measured `26.7 s` on an M1 Max).

## Benchmark summary

All numbers below compare MimicScribe's spoken-form FP16 top-4 weights against unmodified stock Parakeet Ultra (`95eaa59a`) through the same Apple Silicon Core ML build. Full tables, confidence intervals, streaming pipeline metrics, footprint measurements, and methodology live in [`MimicScribe/benchmarks`](https://github.com/MimicScribe/benchmarks/blob/main/live-transcription/results/RESULTS.md) and [`multilingual/RESULTS.md`](https://github.com/MimicScribe/benchmarks/blob/main/multilingual/RESULTS.md).

### Latest shipped revision (`e2061ca2`, 2026-11-30)

| Evaluation | Stock Parakeet Ultra | Spoken-form `e2061ca2` | Change vs. Stock |
|---|---:|---:|---:|
| **Unseen meetings** (46 held-out AMI meetings, ~282k words, raw WER) | 22.70% | **22.10%** | **−0.59 pp** (−1,671 net errors) |
| **Unseen earnings calls — numbers right** (10 held-out Earnings-22 calls, 2,425 figures) | 2,169 (89.4%) | **2,228 (91.9%)** | **+59 figures** (−2.43 pp value error) |
| **Unseen earnings calls — currencies** (171 sites: kept / mangled / front-only / stray) | 141 / 0 / 26 / 0 | **146 / 0 / 0 / 0** | +5 kept, **0** front-only/mangled/stray |
| **Unseen earnings calls — periods after numbers lost** (332 sentence-end sites) | 70 | **74** | +4 (ties `9e462b9f`) |
| **Held-out English edge cases** (12 synthetic stress meetings) | 634 / 642 (98.8%) | **641 / 642 (99.8%)** | **+7 figures** (0/271 window flips) |
| **Fast speech at `1.4×` playback** (5 English stress meetings) | 606 / 661 (91.7%) | **640 / 661 (96.8%)** | **+34 figures** (0 dropped, 0 false repeats) |

- **Live preview digit-flash reduction (`e2061ca2` vs. `9e462b9f`):** Eliminates residual mid-utterance digit flashes in partial previews — **0 of 825** decodes across 80 minutes of unseen multi-speaker meetings (down from 1/825), **0 of 2,883** decodes on dense held-out English stress audio (down from 1/2,874), and **1/122 (0.8%, 0 ordinary digits)** on targeted real-speech flash sites (down from 23/124, 18.5%).
- **Multilingual FLEURS-25 verification (paired INT8 exports of `e2061ca2` vs. `9e462b9f`):** Across all 6,039 primary clips, **−0.043 pp** pooled WER delta (95% CI `−0.089` to `+0.006`), **25/25** languages non-worse, **0.00 pp** non-English number accuracy delta, **0** English leaks across **5,799** non-English clips, and English FLEURS digit emissions drop **4 → 0**.
- **Full streaming pipeline & 25-language baseline (`9e462b9f`, 2026-11-26):** Measured on the prior FP16 top-4 revision with identical bundle layout (`270d9cc4b` build): `13.43%` vs. `13.41%` stock 27-file content WER (`29%` fewer dropped words than stock Parakeet v3 batch), `3.0%` clean-speech deletion alongside `38.7%` overlapped-speech deletion on AMI-16 (`1.4%` clean-speech deletion on `IS1009a`), `97.7%` saved spoken numbers (`2,815/2,882`, `0` window-stitch errors), `10.04%` vs. `10.06%` 25-language FLEURS mean (`1,604/1,786` exact non-EN number parity), and `239 MB` idle / `592–603 MB` active memory for the full MimicScribe macOS app (ASR + diarization + echo cancellation). See [`MimicScribe/benchmarks`](https://github.com/MimicScribe/benchmarks/blob/main/live-transcription/results/RESULTS.md) for all streaming tables and caveats.

## Known limits

- English output is spoken form only; apply downstream inverse text normalization if your application needs formatted digits.
- Non-English languages retain stock Parakeet Ultra digit/text behavior.
- Held-out AMI and Earnings-22 identifiers are kept sealed so they cannot become tuning targets. The 10-call Earnings-22 holdout contains `0` GBP sites; British pound behavior is evaluated on the 22-call development set and synthetic tests.

## What is in this repository (and what is not)

This repository is the public companion for the Core ML weights, spoken-form probe items, and standalone number-scoring utilities:

- [`tools/`](tools/README.md) — pure Python standard-library utilities with zero dependencies, keys, or private data:
  - `tools/numbers/numvocab.py`: English spoken-number word vocabulary and `"oh"` context check
  - `tools/numbers/marker.py`: counted repeat-marker helpers
  - `tools/numbers/scorer/`: form-blind number scorer (`numscore.py`), exact repeat-count scorer (`repeatcount.py`, 231 golden pairs), and paired arm comparison (`paired.py`)
- [`eval/probe_items.tsv`](eval/probe_items.tsv) — 66-item spoken-form probe table (59 number/symbol formats + 7 controls). Note: the `expect` column stores the **stock written/ITN form** (e.g. `4:15`, `127.0.0.1`, `$12.50`) used as a regression pattern to detect unwanted digit output, not the desired spoken-form transcript.
- [`eval/check_probes.py`](eval/check_probes.py) — standalone checker that scores transcripts (`JSONL` or `TSV`) against `eval/probe_items.tsv` for regressions into written/ITN form.
- [`eval/verify_bundle.py`](eval/verify_bundle.py) — SHA-256 and byte-size verifier for all 20 Core ML bundle files at revision `e2061ca2`.

Run the standalone utility and eval self-tests with Python standard library only (no `pytest` or third-party packages required):

```bash
sh tools/run_tests.sh
```

**Closed-source boundary:** The current training pipeline, data mixes, and [MimicScribe](https://mimicscribe.app)'s Swift streaming merge harness are closed-source and not distributed here. The initial October 2026 Model B prototype scripts remain accessible in git history for reference.

## Release history

Full release notes live in [`CHANGELOG.md`](CHANGELOG.md):

| Date | HF Revision | Highlights |
|---|---|---|
| **2026-12-01** | [`e2061ca2`](https://huggingface.co/MimicScribe/parakeet-ultra-spoken-coreml/commit/e2061ca242a3b59960ebb615041217ec6c69e4f1) | Eliminated residual live-preview English digit flashes (`0/825` unseen meetings, `0/2,883` dense held-out English); `22.10%` unseen AMI WER; `2,228/2,425` unseen E22 figures |
| **2026-11-25** | [`9e462b9f`](https://huggingface.co/MimicScribe/parakeet-ultra-spoken-coreml/commit/9e462b9f9d06b61ff3358bb46ba39400b7a91cd2) | Native FP16 top-4 Conformer encoder (L20–23), resolving INT8 noise timing instability and lifting M1 Max ANE throughput to `63.9×` RT; `CC BY-SA 4.0` |
| **2026-11-16** | [`dee963bd`](https://huggingface.co/MimicScribe/parakeet-ultra-spoken-coreml/commit/dee963bd48a45f5726611a9dfe08abc75493f8b2) | First release unfreezing top-4 Conformer encoder layers (INT8) alongside decoder and joint |
| **2026-10-14** | [`5edfc817`](https://huggingface.co/MimicScribe/parakeet-ultra-spoken-coreml/commit/5edfc817ce69dcdf4ca7839bff5ad738e9d390b8) | Model B decoder + joint release (encoder frozen INT8) |

## Credits and lineage

- **Base models:** [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA (CC BY 4.0) and [`moondream/parakeet-ultra`](https://huggingface.co/moondream/parakeet-ultra) by Moondream (CC BY 4.0).
- **Core ML layout & runtime:** [`FluidInference/parakeet-ultra-coreml`](https://huggingface.co/FluidInference/parakeet-ultra-coreml) (CC BY 4.0) and [`FluidAudio`](https://github.com/FluidInference/FluidAudio) (Apache-2.0).
- **Training & alignment stack:** [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [PyTorch](https://pytorch.org), [Lightning](https://github.com/Lightning-AI/pytorch-lightning), [`facebook/wav2vec2-large-960h-lv60-self`](https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self), and [`facebook/hubert-large-ls960-ft`](https://huggingface.co/facebook/hubert-large-ls960-ft).
- **Public corpora used in training and evaluation:** [Earnings-21 and Earnings-22](https://github.com/revdotcom/speech-datasets) (CC BY-SA 4.0), [AMI](https://groups.inf.ed.ac.uk/ami/corpus/), [LibriHeavy](https://huggingface.co/datasets/pkufool/libriheavy), [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0), [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) (CC0), [LibriSpeech-PC](https://www.openslr.org/145/) (CC BY 4.0), [ICSI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/icsi/) (CC BY 4.0), [YODAS-Granary](https://huggingface.co/datasets/espnet/yodas-granary) (CC BY 3.0), [Common Voice](https://commonvoice.mozilla.org/), [People's Speech](https://huggingface.co/datasets/MLCommons/peoples_speech), and synthetic TTS speech.

## License and attribution

- **Code and probe set in this repository (`tools/`, `eval/probe_items.tsv`):** Apache-2.0 ([`LICENSE`](LICENSE)).
- **Fine-tuned model weights (`MimicScribe/parakeet-ultra-spoken-coreml`):** **CC BY-SA 4.0** (matching the Hugging Face model card and the MimicScribe app's third-party notices; derived from CC BY 4.0 Parakeet TDT 0.6B v3 / Parakeet Ultra and including CC BY-SA 4.0 training excerpts from Rev's Earnings-21 and Earnings-22).
- If you build on the weights or utilities, please credit [MimicScribe](https://mimicscribe.app) (`MimicScribe/parakeet-ultra-spoken-coreml`) alongside the upstream Parakeet TDT 0.6B v3, Parakeet Ultra, and FluidInference authors.
