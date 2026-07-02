# Research Summary: Wav2Vec 2.0

**Paper:** *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations* (Baevski, Zhou, Mohamed, Auli — Meta AI, 2020)

## What problem does it solve?

Building accurate automatic speech recognition (ASR) systems traditionally requires
large amounts of transcribed (labeled) audio, which is expensive and unavailable for
most languages. Wav2Vec 2.0 addresses this by learning powerful speech representations
from raw, unlabeled audio through self-supervised pretraining, then fine-tuning on a
much smaller amount of labeled data. This makes it possible to train competitive ASR
systems with as little as 10 minutes of transcribed speech when combined with large
volumes of unlabeled audio.

## How does the architecture work?

The model has three main components:

1. **Feature encoder** — a multi-layer convolutional neural network that takes raw
   waveform audio and produces a sequence of latent speech representations at
   roughly 20ms resolution.
2. **Quantization module** — discretizes the latent representations into a finite
   set of learned "codebook" entries via Gumbel-Softmax, giving the model discrete
   targets to predict during pretraining.
3. **Transformer context network** — takes the continuous latent representations
   (with a portion masked, similar to BERT's masked-language-modeling objective) and
   builds contextualized representations using self-attention.

During pretraining, spans of the latent feature sequence are masked, and the model
is trained with a contrastive loss: for each masked timestep, it must identify the
correct quantized representation among a set of distractors. This forces the
transformer to learn rich contextual and phonetic structure purely from audio, with
no transcripts involved.

For fine-tuning, a linear layer is added on top of the transformer output, and the
whole model is trained with Connectionist Temporal Classification (CTC) loss against
transcribed speech to predict characters/tokens directly.

## Why is it better than previous approaches?

Earlier self-supervised speech methods (e.g. CPC, wav2vec 1.0) generally learned
representations without a discrete quantization step and used weaker contrastive
objectives, or optimized quantization and context learning somewhat separately.
Wav2Vec 2.0 jointly learns the discrete units and the contextualized representations
end-to-end in a single pretraining stage, which produces more transferable features.
As a result, it achieves large gains in low-resource settings — outperforming prior
semi-supervised approaches while needing far less labeled data — and, when fine-tuned
on the full 960 hours of LibriSpeech, reaches word error rates competitive with the
best supervised systems of its time.

## What datasets were used?

- **Pretraining (unlabeled):** LibriSpeech (960 hours) and LibriVox (roughly 53,200
  hours), both English audiobook recordings.
- **Fine-tuning (labeled):** subsets of LibriSpeech ranging from just 10 minutes up
  to the full 960-hour `train-960` split, evaluated on the standard `dev-clean`,
  `dev-other`, `test-clean`, and `test-other` splits.

## What are its limitations?

- Pretraining is computationally expensive, requiring many GPU/TPU-days on large
  unlabeled corpora before fine-tuning even begins.
- Performance still degrades notably on noisier or more acoustically diverse audio
  (`test-other`) compared to clean, read speech (`test-clean`).
- The base architecture is monolingual/English-centric in this paper; cross-lingual
  transfer requires separate multilingual variants (e.g. XLSR).
- Like other CTC-based models, it assumes conditional independence between output
  tokens given the encoder representations, which can limit modeling of complex
  language structure compared to full sequence-to-sequence decoders (e.g. Whisper).
- Inference latency and memory footprint scale with the transformer size, making the
  larger variants less suitable for real-time or edge deployment without further
  optimization.
