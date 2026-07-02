# Evaluation Report

**Model:** `facebook/wav2vec2-base-960h`

**Samples evaluated:** 30

## Summary Metrics

| Metric | Value |
|---|---|
| Word Error Rate (WER) | 0.0474 |
| Character Error Rate (CER) | 0.0156 |
| Mean inference latency (s) | 0.5507 |
| Median inference latency (s) | 0.3579 |
| Min / Max latency (s) | 0.1292 / 2.3142 |
| Mean per-sample WER | 0.0371 |

## Worst 5 Predictions (by WER)

| Audio ID | Ground Truth | Prediction |
|---|---|---|
| 0027 | NOT EXACTLY RETURNED KALIKO | NOT EXACTLY RETURNED CALICO |
| 0020 | THE KING HAS FLED IN DISGRACE AND YOUR FRIENDS ARE | THE KING HAS FLOODIN DISGRACE AND YOUR FRIENDS ARE |
| 0011 | NEAR THE FIRE AND THE ORNAMENTS FRED BROUGHT HOME  | NEAR THE FIRE AND THE ORNAMENTS FRED BROUGHT HOME  |
| 0004 | HE HAS GRAVE DOUBTS WHETHER SIR FREDERICK LEIGHTON | HE HAS GRAVED DOUBTS WHETHER SIR FREDERICK LAYTON' |
| 0005 | LINNELL'S PICTURES ARE A SORT OF UP GUARDS AND AT  | LINILL'S PICTURES ARE A SORT OF UP GUARDS AND ADAM |

## Notes
- WER/CER computed with jiwer against ground truth from the hf-internal-testing/ librispeech_asr_dummy (clean, validation) dataset.
- Latency measured as forward-pass time only (excludes model/data loading).
- See results/predictions.csv for full per-sample outputs.
