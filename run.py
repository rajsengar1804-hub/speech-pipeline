import argparse
from src import inference, evaluate


def main():
    parser = argparse.ArgumentParser(description="Reproducible ASR inference + evaluation pipeline")
    parser.add_argument("--n_samples", type=int, default=30)
    args = parser.parse_args()

    inference.run(args.n_samples)
    evaluate.evaluate()

    print("Pipeline complete. See results/predictions.csv, results/metrics.json, results/report.md")


if __name__ == "__main__":
    main()
