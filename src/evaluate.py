import json
import csv
from pathlib import Path
from statistics import mean, median

from jiwer import wer, cer

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_predictions(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def evaluate():
    pred_path = RESULTS_DIR / "predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(
            f"{pred_path} not found. Run src/inference.py first (or run.py)."
        )

    rows = load_predictions(pred_path)
    ground_truths = [r["ground_truth"] for r in rows]
    predictions = [r["prediction"] for r in rows]
    latencies = [float(r["latency_sec"]) for r in rows]

    overall_wer = wer(ground_truths, predictions)
    overall_cer = cer(ground_truths, predictions)

    per_sample_wer = [
        wer(gt, pr) if gt.strip() else 0.0 for gt, pr in zip(ground_truths, predictions)
    ]

    metrics = {
        "model": "facebook/wav2vec2-base-960h",
        "num_samples": len(rows),
        "word_error_rate": round(overall_wer, 4),
        "character_error_rate": round(overall_cer, 4),
        "latency_seconds": {
            "mean": round(mean(latencies), 4),
            "median": round(median(latencies), 4),
            "min": round(min(latencies), 4),
            "max": round(max(latencies), 4),
        },
        "per_sample_wer": {
            "mean": round(mean(per_sample_wer), 4),
            "min": round(min(per_sample_wer), 4),
            "max": round(max(per_sample_wer), 4),
        },
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    write_report(metrics, rows)


def write_report(metrics: dict, rows: list):
    report_path = RESULTS_DIR / "report.md"
    worst = sorted(
        rows,
        key=lambda r: wer(r["ground_truth"], r["prediction"]) if r["ground_truth"].strip() else 0,
        reverse=True,
    )[:5]

    lines = [
        "# Evaluation Report\n",
        f"**Model:** `{metrics['model']}`\n",
        f"**Samples evaluated:** {metrics['num_samples']}\n",
        "## Summary Metrics\n",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Word Error Rate (WER) | {metrics['word_error_rate']} |",
        f"| Character Error Rate (CER) | {metrics['character_error_rate']} |",
        f"| Mean inference latency (s) | {metrics['latency_seconds']['mean']} |",
        f"| Median inference latency (s) | {metrics['latency_seconds']['median']} |",
        f"| Min / Max latency (s) | {metrics['latency_seconds']['min']} / {metrics['latency_seconds']['max']} |",
        f"| Mean per-sample WER | {metrics['per_sample_wer']['mean']} |",
        "\n## Worst 5 Predictions (by WER)\n",
        "| Audio ID | Ground Truth | Prediction |",
        "|---|---|---|",
    ]
    for r in worst:
        gt = r["ground_truth"][:50].replace("|", " ")
        pr = r["prediction"][:50].replace("|", " ")
        lines.append(f"| {r['audio_id']} | {gt} | {pr} |")

    lines.append(
        "\n## Notes\n"
        "- WER/CER computed with jiwer against LibriSpeech test-clean ground truth.\n"
        "- Latency measured as forward-pass time only (excludes model/data loading).\n"
        "- See results/predictions.csv for full per-sample outputs.\n"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    evaluate()
