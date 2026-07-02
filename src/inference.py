import time
import csv
import argparse
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from datasets import load_dataset

MODEL_ID = "facebook/wav2vec2-base-960h"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_model(device: str):
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model


def load_samples(n_samples: int):
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    n = min(n_samples, len(ds))
    return [ds[i] for i in range(n)]


def transcribe(processor, model, device, audio_array, sampling_rate):
    inputs = processor(
        audio_array, sampling_rate=sampling_rate, return_tensors="pt", padding=True
    )
    input_values = inputs.input_values.to(device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(input_values).logits
    elapsed = time.perf_counter() - start

    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription.strip(), elapsed


def run(n_samples: int = 30):
    RESULTS_DIR.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor, model = load_model(device)
    samples = load_samples(n_samples)

    rows = []
    for idx, example in enumerate(samples):
        audio = example["audio"]
        ground_truth = example["text"].strip().upper()
        prediction, latency = transcribe(
            processor, model, device, audio["array"], audio["sampling_rate"]
        )
        audio_id = f"{idx + 1:04d}"
        rows.append(
            {
                "audio_id": audio_id,
                "ground_truth": ground_truth,
                "prediction": prediction.upper(),
                "latency_sec": round(latency, 4),
            }
        )
        print(f"[{audio_id}] GT: {ground_truth[:60]}")
        print(f"[{audio_id}] PR: {prediction.upper()[:60]}")

    out_path = RESULTS_DIR / "predictions.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["audio_id", "ground_truth", "prediction", "latency_sec"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} predictions to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=30)
    args = parser.parse_args()
    run(args.n_samples)
