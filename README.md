# Reproducible ASR Inference & Evaluation Pipeline

A reproducible pipeline that downloads a pretrained speech model from Hugging Face
(`facebook/wav2vec2-base-960h`), runs inference on a slice of the LibriSpeech
`test-clean` dataset, and evaluates the outputs with WER, CER, and latency metrics.

## Project Structure

```
.
├── README.md
├── requirements.txt
├── run.py                 # single entry point — runs the full pipeline
├── research_report.md     # Part 1: Wav2Vec2 paper summary
├── src/
│   ├── inference.py        # Part 2: model + dataset download, inference, predictions.csv
│   └── evaluate.py          # Part 3: WER/CER/latency metrics, metrics.json, report.md
└── results/
    ├── predictions.csv     # generated after running the pipeline
    ├── metrics.json         # generated after running the pipeline
    └── report.md             # generated after running the pipeline
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Pipeline

```bash
python run.py
```

Optional: control how many audio samples are evaluated (20–50, default 30):

```bash
python run.py --n_samples 40
```

This will:
1. Download `facebook/wav2vec2-base-960h` and its processor from Hugging Face.
2. Stream `n_samples` examples from the LibriSpeech `test-clean` split.
3. Run inference on each sample and save `results/predictions.csv`.
4. Compute WER, CER, and latency statistics and save `results/metrics.json` and `results/report.md`.

## Model

- **Model:** [`facebook/wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h)
- **Dataset:** [`hf-internal-testing/librispeech_asr_dummy`](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) (`clean`, `validation` split, 73 samples) — a script-free, parquet-based LibriSpeech mirror commonly used for quick ASR demos/testing, compatible with current `datasets` library versions.

## Notes on Reproducibility

- All dependencies specify minimum versions in `requirements.txt`.
- The dataset is small (73 samples) and script-free, so it loads directly without
  relying on Hugging Face's legacy dataset-loading-script mechanism, avoiding
  compatibility issues across `datasets` library versions.
- Inference latency is measured as forward-pass time only, excluding one-time
  model/dataset loading, so it reflects steady-state per-sample cost.
- Run on CPU or GPU — the script auto-detects `cuda` availability.

## Author

Raj Pratap Singh Sengar
