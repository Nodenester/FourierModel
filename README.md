# FourierModel

**October 2025** — Archived experiment.

A from-scratch neural language model that uses **Fast Fourier Transform (FFT)** instead of attention to aggregate sequence information for next-token prediction. No PyTorch, no TensorFlow — pure NumPy with manual gradient computation.

## How It Works

1. Each token gets a learned embedding vector
2. The sequence of embeddings is passed through FFT to extract frequency-domain features
3. Frequency magnitudes are aggregated with exponential-decay weighting
4. The resulting vector is compared against all token embeddings to predict the next token
5. Gradients are computed analytically and applied via SGD

Training is parallelized across CPU cores using Python's `multiprocessing.Pool`.

## Details

- **Dataset**: Tiny Shakespeare (auto-downloaded from karpathy/char-rnn)
- **Tokenizer**: BPE (HuggingFace `tokenizers`), vocab size 500
- **Embedding dim**: 64
- **Context length**: 64 tokens
- **Parameters**: ~32,000 (just the embedding matrix)

## Tech Stack

- Python 3
- NumPy / SciPy (FFT)
- HuggingFace `tokenizers` (BPE)
- No deep learning frameworks

## Usage

```bash
pip install numpy scipy requests tqdm tokenizers
python train_fourier_embeddings.py
```

The script downloads the Shakespeare dataset automatically and trains for 100 epochs.

## License

MIT
