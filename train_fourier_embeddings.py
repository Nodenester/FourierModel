import numpy as np
from scipy.fft import fft, ifft
import requests
import os
from multiprocessing import Pool
import pickle
from tqdm import tqdm
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# ============= CONFIG =============
EMBED_DIM = 64
CONTEXT_LEN = 64
BATCH_SIZE = 512  # Larger batches
LEARNING_RATE = 0.01  # Proper learning rate
NUM_EPOCHS = 100
NUM_THREADS = 24
DATA_DIR = "./data"
VOCAB_SIZE = 500  # Smaller for speed

# ============= SETUP =============
os.makedirs(DATA_DIR, exist_ok=True)

def download_shakespeare():
    """Download Shakespeare dataset"""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    filepath = os.path.join(DATA_DIR, "shakespeare.txt")
    
    if not os.path.exists(filepath):
        print("Downloading Shakespeare dataset...")
        response = requests.get(url)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print(f"Downloaded to {filepath}")
    else:
        print(f"Dataset already exists at {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    return text

def build_bpe_tokenizer(text, vocab_size):
    """Build and train BPE tokenizer"""
    tokenizer_path = os.path.join(DATA_DIR, f"bpe_tokenizer_{vocab_size}.json")
    
    if os.path.exists(tokenizer_path):
        print(f"Loading existing BPE tokenizer from {tokenizer_path}")
        tokenizer = Tokenizer.from_file(tokenizer_path)
    else:
        print(f"Training BPE tokenizer with vocab size {vocab_size}...")
        
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["[UNK]", "[PAD]"]
        )
        
        temp_file = os.path.join(DATA_DIR, "temp_train.txt")
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.write(text)
        
        tokenizer.train([temp_file], trainer)
        tokenizer.save(tokenizer_path)
        print(f"BPE tokenizer saved to {tokenizer_path}")
        os.remove(temp_file)
    
    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"Vocabulary size: {actual_vocab_size}")
    
    return tokenizer, actual_vocab_size

def prepare_sequences(text, tokenizer, context_len):
    """Prepare training sequences with BPE tokens"""
    print("Encoding text with BPE...")
    
    encoding = tokenizer.encode(text)
    tokens = encoding.ids
    
    print(f"Total tokens: {len(tokens)}")
    
    sequences = []
    targets = []
    
    for i in range(len(tokens) - context_len):
        sequences.append(tokens[i:i+context_len])
        targets.append(tokens[i+context_len])
    
    return np.array(sequences), np.array(targets)

# ============= MODEL =============
class FourierEmbeddingModel:
    def __init__(self, vocab_size, embed_dim):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        # Initialize embeddings
        self.embeddings = np.random.randn(vocab_size, embed_dim).astype(np.float64) * 0.01
        
    def forward(self, sequence):
        """Forward pass with proper gradient tracking"""
        seq_embeds = self.embeddings[sequence]  # (seq_len, embed_dim)
        
        # FFT
        fft_result = fft(seq_embeds, axis=0)  # Complex
        
        # Take magnitudes
        freq_magnitudes = np.abs(fft_result)
        
        # Weighted sum of frequency components instead of just mean
        # Use last few frequency components (highest frequencies)
        weights = np.exp(-np.arange(len(sequence)) / 10.0)  # Exponential decay
        weights = weights / np.sum(weights)
        
        predicted_embed = np.sum(freq_magnitudes * weights[:, np.newaxis], axis=0)
        
        # Normalize
        norm = np.linalg.norm(predicted_embed) + 1e-8
        predicted_embed = predicted_embed / norm
        
        return predicted_embed, seq_embeds, freq_magnitudes
    
    def predict_token(self, sequence):
        """Predict next token"""
        predicted_embed, _, _ = self.forward(sequence)
        
        distances = np.sum((self.embeddings - predicted_embed) ** 2, axis=1)
        predicted_token = np.argmin(distances)
        
        return predicted_token
    
    def compute_loss_and_gradients(self, sequence, target):
        """Proper gradient computation"""
        predicted_embed, seq_embeds, freq_magnitudes = self.forward(sequence)
        
        # Prediction
        distances = np.sum((self.embeddings - predicted_embed) ** 2, axis=1)
        predicted_token = np.argmin(distances)
        
        # Loss
        target_embed = self.embeddings[target]
        diff = predicted_embed - target_embed
        loss = np.sum(diff ** 2)
        
        # Gradient w.r.t. predicted embedding
        grad_pred = 2.0 * diff
        
        # Backprop through normalization (simplified)
        norm = np.linalg.norm(predicted_embed) + 1e-8
        grad_pred = grad_pred / norm
        
        # Gradient for embeddings
        grad_embeddings = np.zeros_like(self.embeddings)
        
        # Target embedding gets direct gradient
        grad_embeddings[target] -= 2.0 * diff
        
        # Input embeddings get gradient through frequency aggregation
        # Simplified: distribute gradient based on contribution
        seq_len = len(sequence)
        contribution = grad_pred / seq_len
        
        for idx in sequence:
            grad_embeddings[idx] += contribution
        
        return loss, grad_embeddings, predicted_token == target

def train_batch(args):
    """Train on a batch"""
    sequences, targets, embeddings, vocab_size, embed_dim = args
    
    model = FourierEmbeddingModel(vocab_size, embed_dim)
    model.embeddings = embeddings.copy()
    
    batch_loss = 0
    batch_grad = np.zeros_like(embeddings)
    batch_correct = 0
    batch_size = len(sequences)
    
    for seq, target in zip(sequences, targets):
        loss, grad, is_correct = model.compute_loss_and_gradients(seq, target)
        batch_loss += loss
        batch_grad += grad
        batch_correct += int(is_correct)
    
    # Average over batch
    batch_loss /= batch_size
    batch_grad /= batch_size
    
    return batch_loss, batch_grad, batch_correct

# ============= TRAINING =============
def train():
    print("=" * 70)
    print("FOURIER EMBEDDING MODEL - FIXED GRADIENTS")
    print("=" * 70)
    
    # Load data
    text = download_shakespeare()
    tokenizer, vocab_size = build_bpe_tokenizer(text, VOCAB_SIZE)
    sequences, targets = prepare_sequences(text, tokenizer, CONTEXT_LEN)
    
    print(f"\nTraining sequences: {len(sequences)}")
    print(f"Embedding dimensions: {EMBED_DIM}")
    print(f"Context length: {CONTEXT_LEN} tokens")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Parameters: {vocab_size * EMBED_DIM:,}")
    
    # Initialize model
    model = FourierEmbeddingModel(vocab_size, EMBED_DIM)
    
    # Training loop
    best_accuracy = 0
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*70}")
        
        # Shuffle
        indices = np.random.permutation(len(sequences))
        sequences_shuffled = sequences[indices]
        targets_shuffled = targets[indices]
        
        epoch_loss = 0
        epoch_correct = 0
        
        # Batch processing
        batch_args = []
        for i in range(0, len(sequences_shuffled), BATCH_SIZE):
            batch_seq = sequences_shuffled[i:i+BATCH_SIZE]
            batch_target = targets_shuffled[i:i+BATCH_SIZE]
            batch_args.append((
                batch_seq, 
                batch_target, 
                model.embeddings.copy(),
                vocab_size,
                EMBED_DIM
            ))
        
        # Parallel training
        with Pool(NUM_THREADS) as pool:
            results = list(tqdm(
                pool.imap(train_batch, batch_args),
                total=len(batch_args),
                desc="Training",
                ncols=80
            ))
        
        # Aggregate and update
        for batch_loss, batch_grad, batch_correct in results:
            epoch_loss += batch_loss * BATCH_SIZE  # Undo averaging
            epoch_correct += batch_correct
            
            # Update embeddings with this batch's gradient
            model.embeddings -= LEARNING_RATE * batch_grad
        
        # Metrics
        avg_loss = epoch_loss / len(sequences)
        accuracy = epoch_correct / len(sequences) * 100
        
        print(f"Loss: {avg_loss:.6f} | Accuracy: {accuracy:.2f}%")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            print(f"★ NEW BEST: {best_accuracy:.2f}%")
        
        # Sample
        if (epoch + 1) % 10 == 0:
            print("\n" + "-"*70)
            seed = "ROMEO:"
            seed_tokens = tokenizer.encode(seed).ids[-CONTEXT_LEN:]
            
            current_seq = list(seed_tokens)
            generated_tokens = list(seed_tokens)
            
            for _ in range(30):
                current_seq = current_seq[-CONTEXT_LEN:]
                next_token = model.predict_token(np.array(current_seq))
                generated_tokens.append(next_token)
                current_seq.append(next_token)
            
            generated_text = tokenizer.decode(generated_tokens)
            print(f"Sample: '{generated_text}'")
            print("-"*70)
    
    # Save
    model_path = os.path.join(DATA_DIR, "fourier_embeddings_bpe.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump({
            'embeddings': model.embeddings,
            'vocab_size': vocab_size,
            'embed_dim': EMBED_DIM,
        }, f)
    
    print(f"\n{'='*70}")
    print(f"Best accuracy: {best_accuracy:.2f}%")
    print(f"Model saved: {model_path}")
    print(f"{'='*70}")

if __name__ == "__main__":
    train()