# ACE-Step Nano: Implementation Plan (Task-Based)

## Overview

Build a **nano version of ACE-Step** on Mac Mini 16GB in **7 phases with 25+ verifiable tasks**.

Each task is small, focused, and can be verified together.

---

## 🎯 Phase 1: Foundation Setup (Days 1-2)

### Task 1.1: Create Folder Structure
**Objective**: Set up project directories
**Status**: [x] ✅ VERIFIED

```bash
# Create these folders
mkdir -p src/{audio,text,diffusion,training,inference,utils}
mkdir -p notebooks tests
mkdir -p data/{raw,processed}
mkdir -p checkpoints/{encoder,diffusion,full_model}
```

**Verification**:
- [ ] Run `tree -L 2` and see complete folder structure
- [ ] All 11 folders exist
- [ ] Can list: `ls -R src/`

---

### Task 1.2: Install & Verify uv
**Objective**: Setup package manager
**Status**: [x] ✅ VERIFIED

```bash
# Install uv (if not done)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Verify
uv --version
```

**Verification**:
- [ ] `uv --version` shows v0.x.x
- [ ] `which uv` shows uv location
- [ ] Can run: `uv run python --version`

---

### Task 1.3: Setup Virtual Environment
**Objective**: Create venv and install dependencies
**Status**: [x] ✅ VERIFIED

```bash
cd learn-ace-step
uv sync
```

**Verification**:
- [ ] `uv sync` completes without errors
- [ ] `.venv/` folder exists
- [ ] Run: `uv run python -c "import torch; print(torch.__version__)"`

---

### Task 1.4: Verify Mac Mini Setup
**Objective**: Check MPS (Metal GPU) is available
**Status**: [x] ✅ VERIFIED

```bash
# Check system specs
sysctl hw.memsize  # Should show 16GB

# Check MPS
uv run python -c "
import torch
print(f'MPS Available: {torch.backends.mps.is_available()}')
print(f'Device: {torch.device(\"mps\" if torch.backends.mps.is_available() else \"cpu\")}')
"
```

**Verification**:
- [ ] Memory shows ~17GB (16GB)
- [ ] MPS Available: True
- [ ] All core dependencies import: torch, librosa, transformers

---

## 🎯 Phase 2: Audio Encoder (Days 3-4)

### Task 2.1: Design Audio Encoder Architecture
**Objective**: Create encoder blueprint
**Status**: [ ] Not Started

**File**: `src/audio/encoder.py`

---

## 📊 Visual Guide: What Each Layer Does

### Complete Flow Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│ REAL AUDIO WAVEFORM (from speaker)                               │
│ Shape: (batch=1, channels=1, length=160000 samples)             │
│        └─ 1 sample  └─ mono  └─ 10 seconds at 16kHz             │
└──────────────────────────────────────────────────────────────────┘
                              ↓
         ╔════════════════════════════════════════════════╗
         ║  LAYER 1: Conv1d(1→16, stride=2)              ║
         ║  ─────────────────────────────────            ║
         ║  What: Slide 16 different filters over audio  ║
         ║  Why:  Extract patterns (frequencies, etc)    ║
         ║                                                ║
         ║  Filter 1 might learn: Low frequencies        ║
         ║  Filter 2 might learn: High frequencies       ║
         ║  Filter 3-16: Other audio features            ║
         ║                                                ║
         ║  stride=2: Skip every other sample            ║
         ║           (Compress: 160000 → 80000)          ║
         ║                                                ║
         ║  Input:  (1, 1,  160000)                      ║
         ║  Output: (1, 16,  80000)   [activated w ReLU]║
         ╚════════════════════════════════════════════════╝
                              ↓
         ╔════════════════════════════════════════════════╗
         ║  LAYER 2: Conv1d(16→8, stride=2)              ║
         ║  ──────────────────────────────               ║
         ║  What: Combine 16 features → 8 abstract ones  ║
         ║  Why:  Mix patterns, keep important stuff     ║
         ║                                                ║
         ║  Think of it like:                            ║
         ║  - Layer 1 found many small patterns          ║
         ║  - Layer 2 groups similar patterns together   ║
         ║  - Creates higher-level features              ║
         ║                                                ║
         ║  stride=2: Compress again: 80000 → 40000      ║
         ║                                                ║
         ║  Input:  (1, 16,  80000)                      ║
         ║  Output: (1, 8,   40000)   [activated w ReLU]║
         ╚════════════════════════════════════════════════╝
                              ↓
         ╔════════════════════════════════════════════════╗
         ║  LAYER 3: Conv1d(8→8, stride=2)               ║
         ║  ──────────────────────────────               ║
         ║  What: Refine 8 features (stay at 8)          ║
         ║  Why:  Final compression + bottleneck!        ║
         ║                                                ║
         ║  CRITICAL LAYER:                              ║
         ║  Only 8 channels × ~20 time steps = 160 dims  ║
         ║  Must capture ALL audio info here!            ║
         ║  This is the "bottleneck" ← forces learning  ║
         ║                                                ║
         ║  stride=2: Final compression: 40000 → 20000   ║
         ║                                                ║
         ║  Input:  (1, 8,   40000)                      ║
         ║  Output: (1, 8,   20000)   [NO activation!]   ║
         ╚════════════════════════════════════════════════╝
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│ LATENT REPRESENTATION (compressed audio essence)                 │
│ Shape: (batch=1, channels=8, length=~20000)                     │
│                                                                   │
│ Compression: 160000 / 20000 = 8x smaller!                       │
│ Total info: 8 × 20 = ~160 numbers (vs 160k originally)          │
│                                                                   │
│ This latent is:                                                  │
│ ✅ Tiny (8x compression)                                         │
│ ✅ Packed with audio info (bottleneck principle)                 │
│ ✅ Ready for diffusion to manipulate it                          │
│ ✅ Fast to process                                               │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Understanding Conv1d in Detail

### How Conv1d Works (Simplified)

```
WAVEFORM (sequence of audio samples):
┌─────────────────────────────────┐
│ s₀ s₁ s₂ s₃ s₄ s₅ s₆ s₇ s₈ ... │
└─────────────────────────────────┘

FILTER (kernel_size=4):
┌──────────────┐
│ w₁ w₂ w₃ w₄ │ ← These are learned weights
└──────────────┘

CONVOLUTION ACTION (stride=2):
Step 1: [s₀, s₁, s₂, s₃] × [w₁, w₂, w₃, w₄] = output₀
         ↑    ↑   ↑   ↑
         These 4 samples multiplied by 4 weights, summed

Step 2: [s₂, s₃, s₄, s₅] × [w₁, w₂, w₃, w₄] = output₁
         ↑         Skip from position 0 to 2 (stride=2)

Step 3: [s₄, s₅, s₆, s₇] × [w₁, w₂, w₃, w₄] = output₂

...and so on
```

### Why stride=2?

```
WITHOUT stride=2 (stride=1):
Input:  160000 samples
Output: 159997 samples (almost same size)
        ❌ Not much compression

WITH stride=2:
Input:  160000 samples
Output: 80000 samples (half!)
        ✅ Good compression
        ✅ Processes faster
```

---

## 📐 Tensor Shape Tracking (Debug Tool)

When you code it, add these print statements to understand the flow:

```python
x = torch.randn(1, 1, 160000)
print(f"Input: {x.shape}")  # torch.Size([1, 1, 160000])

x = enc1(x)
print(f"After enc1:    {x.shape}")  # torch.Size([1, 16, 80000])
print(f"  └─ 16 filters × compression 2x")

x = torch.relu(x)
print(f"After ReLU 1:  {x.shape}")  # torch.Size([1, 16, 80000]) (unchanged)

x = enc2(x)
print(f"After enc2:    {x.shape}")  # torch.Size([1, 8, 40000])
print(f"  └─ 8 output channels × compression 2x (total 4x)")

x = torch.relu(x)
print(f"After ReLU 2:  {x.shape}")  # torch.Size([1, 8, 40000]) (unchanged)

x = enc3(x)
print(f"After enc3:    {x.shape}")  # torch.Size([1, 8, 20000])
print(f"  └─ Still 8 channels × compression 2x (total 8x!)")

print(f"\nFinal latent: {x.shape}")
print(f"Compression ratio: {160000 / 20000}x")
```

---

## 🧮 Parameter Count Explained

```
Layer 1: Conv1d(in=1, out=16, kernel=4)
  Weights per filter: 1 × 4 = 4
  Biases per filter: 1
  Total per filter: 5
  Total for 16 filters: 5 × 16 = 80 params

Layer 2: Conv1d(in=16, out=8, kernel=4)
  Weights per filter: 16 × 4 = 64
  Biases per filter: 1
  Total per filter: 65
  Total for 8 filters: 65 × 8 = 520 params

Layer 3: Conv1d(in=8, out=8, kernel=4)
  Weights per filter: 8 × 4 = 32
  Biases per filter: 1
  Total per filter: 33
  Total for 8 filters: 33 × 8 = 264 params

TOTAL: 80 + 520 + 264 = 864 params ✓ Tiny!
```

---

## 💾 The Complete Code

```python
import torch
import torch.nn as nn

class AudioEncoder(nn.Module):
    """
    Ultra-tiny audio encoder for Mac Mini

    Compresses audio from 160000 samples to 8×20000 latent
    Compression ratio: 8x

    Think of it as:
    - Layer 1: Extract features (1 → 16 channels)
    - Layer 2: Combine features (16 → 8 channels)
    - Layer 3: Final bottleneck (8 → 8 channels) ← LATENT!
    """
    def __init__(self):
        super().__init__()

        # === LAYER 1: Feature Extraction ===
        # Input:  (batch, 1, 160000)  — raw waveform
        # Output: (batch, 16, 80000)  — 16 feature maps, half length
        #
        # What it does:
        #   16 different filters slide over audio
        #   Each filter learns different features
        #   stride=2 compresses the time dimension
        self.enc1 = nn.Conv1d(
            in_channels=1,      # 1 input channel (mono audio)
            out_channels=16,    # 16 output feature maps
            kernel_size=4,      # Filter size: 4 samples
            stride=2,           # Skip every other position
            padding=1           # Add padding to preserve length
        )

        # === LAYER 2: Feature Refinement ===
        # Input:  (batch, 16, 80000)  — 16 feature maps
        # Output: (batch, 8, 40000)   — 8 refined features
        #
        # What it does:
        #   Takes 16 features → combines to 8 abstract features
        #   Like mixing 16 colors to get 8 main colors
        #   stride=2 compresses further
        self.enc2 = nn.Conv1d(
            in_channels=16,
            out_channels=8,
            kernel_size=4,
            stride=2,
            padding=1
        )

        # === LAYER 3: Bottleneck (LATENT LAYER) ===
        # Input:  (batch, 8, 40000)   — 8 features
        # Output: (batch, 8, 20000)   — LATENT REPRESENTATION
        #
        # What it does:
        #   CRITICAL: This is the information bottleneck!
        #   Only 8 channels × ~20K time = ~160 numbers
        #   Forces encoder to learn essential audio patterns
        #   No activation here - keep raw latent values
        self.enc3 = nn.Conv1d(
            in_channels=8,
            out_channels=8,     # Same in/out channels
            kernel_size=4,
            stride=2,
            padding=1
        )

    def forward(self, x):
        """
        Forward pass: audio → latent

        x: (batch, 1, 160000) audio waveform
        returns: (batch, 8, 20000) latent representation
        """
        # Layer 1: Extract features
        # (batch, 1, 160000) → (batch, 16, 80000)
        x = self.enc1(x)
        x = torch.relu(x)  # Keep positive activations

        # Layer 2: Refine features
        # (batch, 16, 80000) → (batch, 8, 40000)
        x = self.enc2(x)
        x = torch.relu(x)  # Keep positive activations

        # Layer 3: Bottleneck to latent
        # (batch, 8, 40000) → (batch, 8, 20000)
        x = self.enc3(x)
        # NO activation - keep raw latent

        return x  # Latent representation!


# === TEST CODE ===
if __name__ == "__main__":
    # Create encoder
    encoder = AudioEncoder()

    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"✅ AudioEncoder created!")
    print(f"   Total parameters: {total_params}")

    # Test with dummy audio
    dummy_audio = torch.randn(1, 1, 160000)
    latent = encoder(dummy_audio)

    # Print results
    print(f"\nInput shape:  {dummy_audio.shape}")
    print(f"Output shape: {latent.shape}")
    compression = dummy_audio.numel() / latent.numel()
    print(f"Compression:  {compression:.1f}x")
    print(f"\n✅ Success! Encoder working properly!")
```

---

## ✅ Verification Checklist

After you implement Task 2.1:

- [ ] File `src/audio/encoder.py` created
- [ ] `AudioEncoder` class defined with 3 layers
- [ ] Can instantiate: `encoder = AudioEncoder()`
- [ ] Forward pass works: `latent = encoder(torch.randn(1, 1, 160000))`
- [ ] Output shape is `(1, 8, 20000)` or very close
- [ ] Parameter count is ~864 (or nearby, not thousands!)
- [ ] Print shapes at each layer to verify the flow
- [ ] Run test code without errors
- [ ] Understand what each layer does (write a comment in your own words)

---

### Task 2.2: Implement Audio Decoder
**Objective**: Create mirror decoder
**Status**: [ ] Not Started

**File**: `src/audio/decoder.py`

```python
import torch
import torch.nn as nn

class AudioDecoder(nn.Module):
    """
    Mirror of encoder - reconstructs audio from latents
    Input: (batch, 8, 20)       # From encoder
    Output: (batch, 1, 160000)  # Reconstructed audio
    """
    def __init__(self):
        super().__init__()
        # 3 transpose conv layers (8x upsampling)
        self.dec1 = nn.ConvTranspose1d(8, 16, kernel_size=4, stride=2, padding=1)
        self.dec2 = nn.ConvTranspose1d(16, 8, kernel_size=4, stride=2, padding=1)
        self.dec3 = nn.ConvTranspose1d(8, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        x = torch.relu(self.dec1(x))
        x = torch.relu(self.dec2(x))
        x = torch.tanh(self.dec3(x))  # Output in [-1, 1]
        return x
```

**Verification**:
- [ ] File `src/audio/decoder.py` exists
- [ ] `AudioDecoder` class defined
- [ ] Can instantiate: `decoder = AudioDecoder()`
- [ ] Parameter count: ~5,000-10,000

---

### Task 2.3: Create Audio Preprocessing Utility
**Objective**: Load and prepare audio data
**Status**: [ ] Not Started

**File**: `src/audio/preprocessor.py`

```python
import librosa
import numpy as np

class AudioPreprocessor:
    def __init__(self, sr=16000, duration=10):
        self.sr = sr
        self.duration = duration
        self.samples = sr * duration

    def load_audio(self, audio_path):
        """Load and preprocess audio"""
        audio, sr = librosa.load(audio_path, sr=self.sr, duration=self.duration)

        # Pad or trim to exact length
        if len(audio) < self.samples:
            audio = np.pad(audio, (0, self.samples - len(audio)))
        else:
            audio = audio[:self.samples]

        # Normalize
        audio = audio / (np.max(np.abs(audio)) + 1e-8)

        return audio  # shape: (160000,)
```

**Verification**:
- [ ] File `src/audio/preprocessor.py` exists
- [ ] `AudioPreprocessor` class works
- [ ] Can load audio: `preprocessor.load_audio("audio.wav")`
- [ ] Output shape: (160000,)

---

### Task 2.4: Build Encoder-Decoder Train Loop
**Objective**: Train encoder/decoder to reconstruct audio
**Status**: [ ] Not Started

**File**: `notebooks/02_train_encoder.ipynb` or `src/audio/train_encoder.py`

```python
import torch
from torch.optim import Adam
from src.audio.encoder import AudioEncoder
from src.audio.decoder import AudioDecoder

def train_encoder(num_epochs=10, batch_size=1, learning_rate=1e-3):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    encoder = AudioEncoder().to(device)
    decoder = AudioDecoder().to(device)

    optimizer = Adam(list(encoder.parameters()) + list(decoder.parameters()),
                     lr=learning_rate)
    criterion = torch.nn.L1Loss()  # L1 better for audio

    for epoch in range(num_epochs):
        # TODO: Load batch of audio
        # audio_batch: (batch, 160000)

        # Encode
        latent = encoder(audio_batch)  # (batch, 8, 20)

        # Decode
        reconstructed = decoder(latent)  # (batch, 1, 160000)

        # Loss
        loss = criterion(reconstructed, audio_batch)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
```

**Verification**:
- [ ] Can run training loop without errors
- [ ] Loss decreases over epochs
- [ ] Memory usage stays < 80%
- [ ] Saves checkpoint: `checkpoints/encoder/latest.pt`

---

## 🎯 Phase 3: Text Encoding (Days 5-6)

### Task 3.1: Create Text Encoder
**Objective**: Embed text to vector
**Status**: [ ] Not Started

**File**: `src/text/encoder.py`

```python
import torch
from transformers import AutoTokenizer, AutoModel

class TextEncoder(torch.nn.Module):
    """
    Frozen text encoder using DistilBERT-tiny
    Input: text prompt (string)
    Output: embedding (312-dim vector)
    """
    def __init__(self, model_name="microsoft/distilbert-small-uncased"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.eval()  # Freeze

    def forward(self, texts):
        """texts: list of strings"""
        tokens = self.tokenizer(texts, padding=True, truncation=True,
                               return_tensors="pt")
        with torch.no_grad():
            outputs = self.encoder(**tokens)
        # Use CLS token (first token) as embedding
        return outputs.last_hidden_state[:, 0, :]  # (batch, 312)
```

**Verification**:
- [ ] File `src/text/encoder.py` exists
- [ ] `TextEncoder` class instantiates
- [ ] Embedding output shape: (batch, 312)
- [ ] Model size < 150MB
- [ ] Load time < 2 seconds

---

### Task 3.2: Test Text Encoding
**Objective**: Verify text embeddings work
**Status**: [ ] Not Started

```python
# Test in notebook
from src.text.encoder import TextEncoder

encoder = TextEncoder()

# Test prompts
prompts = [
    "upbeat electronic music with drums",
    "calm ambient piano",
    "groovy funk bass"
]

embeddings = encoder(prompts)
print(f"Shape: {embeddings.shape}")  # Should be (3, 312)
print(f"Embedding range: {embeddings.min():.3f} to {embeddings.max():.3f}")
```

**Verification**:
- [ ] Can encode 3 prompts without error
- [ ] Output shape: (3, 312)
- [ ] Values in reasonable range (-1 to 1)
- [ ] No GPU memory leak (frozen model)

---

## 🎯 Phase 4: Diffusion Model (Days 7-9)

### Task 4.1: Create Noise Scheduler
**Objective**: Define noise addition/removal schedule
**Status**: [ ] Not Started

**File**: `src/diffusion/scheduler.py`

```python
import numpy as np
import torch

class NoiseScheduler:
    """Cosine noise schedule for DDPM"""
    def __init__(self, num_steps=1000, s=0.008):
        self.num_steps = num_steps

        # Cosine schedule
        steps = np.arange(num_steps + 1)
        alphas = np.cos(((steps / num_steps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas = alphas / alphas[0]

        betas = 1 - alphas[1:] / alphas[:-1]
        self.betas = np.clip(betas, 0.0001, 0.9999)
        self.alphas = alphas[:-1]
        self.alphas_cumprod = np.cumprod(self.alphas)

    def add_noise(self, x, t):
        """Add noise at timestep t"""
        alpha = torch.tensor(self.alphas_cumprod[t])
        noise = torch.randn_like(x)

        noisy = torch.sqrt(alpha) * x + torch.sqrt(1 - alpha) * noise
        return noisy, noise
```

**Verification**:
- [ ] Scheduler instantiates: `scheduler = NoiseScheduler()`
- [ ] Can add noise: `noisy, target_noise = scheduler.add_noise(x, t)`
- [ ] Alphas decrease from 1 to ~0
- [ ] Betas in valid range [0.0001, 0.9999]

---

### Task 4.2: Build Tiny U-Net
**Objective**: Create diffusion model backbone
**Status**: [ ] Not Started

**File**: `src/diffusion/model.py`

```python
import torch
import torch.nn as nn

class TinyUNet(nn.Module):
    """
    Ultra-tiny U-Net for Mac Mini
    Input: (batch, 8, 20) latent + time + condition
    Output: (batch, 8, 20) noise prediction
    """
    def __init__(self, latent_dim=8, time_dim=32, cond_dim=312):
        super().__init__()

        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim)
        )

        # Condition projection
        self.cond_proj = nn.Linear(cond_dim, latent_dim)

        # Simple 2-layer bottleneck
        self.fc1 = nn.Linear(8 * 20, 64)
        self.fc2 = nn.Linear(64, 8 * 20)

    def forward(self, x, t, cond):
        # x: (batch, 8, 20)
        # t: (batch, 1) or scalar
        # cond: (batch, 312)

        batch_size = x.shape[0]

        # Time embedding
        t_emb = self.time_embed(torch.tensor([[t]], dtype=torch.float32))

        # Flatten and process
        x_flat = x.view(batch_size, -1)

        # Project condition
        cond_proj = self.cond_proj(cond)  # (batch, 8)
        cond_proj_flat = cond_proj.view(batch_size, -1)

        # Simple bottleneck
        h = torch.relu(self.fc1(x_flat + cond_proj_flat))
        out = self.fc2(h)

        return out.view(batch_size, 8, 20)
```

**Verification**:
- [ ] Model instantiates: `model = TinyUNet()`
- [ ] Forward pass works: `output = model(x, t=500, cond)`
- [ ] Output shape matches input: (batch, 8, 20)
- [ ] Parameter count: ~3,000-5,000

---

### Task 4.3: Implement DDIM Sampler
**Objective**: Fast sampling (4 steps instead of 1000)
**Status**: [ ] Not Started

**File**: `src/diffusion/sampler.py`

```python
import torch

class DDIMSampler:
    """Fast sampling using DDIM"""
    def __init__(self, scheduler, num_steps=4):
        self.scheduler = scheduler
        self.num_steps = num_steps

        # Subset of timesteps
        step_ratio = len(scheduler.alphas) // num_steps
        self.timesteps = list(range(0, len(scheduler.alphas), step_ratio))[:num_steps]

    def sample(self, model, shape, cond, device='mps'):
        """Generate sample in num_steps"""
        x = torch.randn(shape, device=device)

        for i, t in enumerate(reversed(self.timesteps)):
            # Predict noise
            pred_noise = model(x, t, cond)

            # Denoise step (simplified DDIM)
            alpha = self.scheduler.alphas_cumprod[t]
            x = (x - (1 - alpha) * pred_noise) / torch.sqrt(alpha)

        return x
```

**Verification**:
- [ ] Sampler instantiates: `sampler = DDIMSampler(scheduler)`
- [ ] Can generate: `latent = sampler.sample(model, shape, cond)`
- [ ] Output shape: (1, 8, 20)
- [ ] Takes < 10 seconds for 4 steps

---

## 🎯 Phase 5: Full Training Pipeline (Days 10-12)

### Task 5.1: Create Training Loop
**Objective**: Train encoder + diffusion together
**Status**: [ ] Not Started

```python
# Training pseudocode - you implement!
for epoch in range(num_epochs):
    for audio_batch, text_batch in dataloader:
        # 1. Encode audio to latent
        latent = encoder(audio_batch)

        # 2. Sample random timestep
        t = random(0, 1000)

        # 3. Add noise
        noisy_latent, target_noise = scheduler.add_noise(latent, t)

        # 4. Encode text
        text_cond = text_encoder(text_batch)

        # 5. Predict noise
        pred_noise = diffusion_model(noisy_latent, t, text_cond)

        # 6. Loss
        loss = MSE(pred_noise, target_noise)

        # 7. Backward
        loss.backward()
        optimizer.step()
```

**Verification**:
- [ ] Can train for 1 epoch without OOM
- [ ] Loss decreases
- [ ] Can save checkpoint

---

## 🎯 Phase 6: Inference (Days 13-14)

### Task 6.1: Create Inference Pipeline
**Objective**: End-to-end generation
**Status**: [ ] Not Started

```python
class MusicGenerationPipeline:
    def generate(self, prompt, duration=10, num_steps=4):
        # 1. Encode text
        text_cond = text_encoder([prompt])

        # 2. Sample latent with diffusion
        latent = sampler.sample(diffusion_model, (1, 8, 20), text_cond)

        # 3. Decode to audio
        audio = decoder(latent)

        return audio
```

**Verification**:
- [ ] Can generate 10-second audio from text
- [ ] Generation time < 10 seconds
- [ ] Audio is valid waveform [-1, 1]

---

## 🎯 Phase 7: Web Interface (Day 15)

### Task 7.1: Create Gradio Demo
**Objective**: Interactive web interface
**Status**: [ ] Not Started

```python
import gradio as gr

def generate_music(prompt, duration, seed):
    # Use pipeline to generate
    audio = pipeline.generate(prompt, duration)
    return (16000, audio)

with gr.Blocks() as demo:
    gr.Markdown("# 🎵 Nano ACE-Step Music Generator")

    with gr.Row():
        prompt = gr.Textbox(label="Music Description")
        duration = gr.Slider(5, 10, value=10, label="Duration (seconds)")

    generate_btn = gr.Button("Generate Music", variant="primary")
    output = gr.Audio(label="Generated Audio")

    generate_btn.click(generate_music,
                       inputs=[prompt, duration],
                       outputs=output)

demo.launch()
```

**Verification**:
- [ ] Gradio app runs: `uv run python app.py`
- [ ] Can generate from web interface
- [ ] Audio plays in browser

---

## 📚 Architecture Reference

### System Diagram
```
Text Prompt
    ↓
TextEncoder (frozen, DistilBERT-tiny)
    ↓ (312-dim)
Condition Projector
    ↓
Diffusion Model (4 steps, TinyUNet)
    ↓ (generates latent)
AudioDecoder
    ↓
Audio Output (10 seconds, 16kHz)
```

### Component Sizes
- **Text Encoder**: 22M params, ~100 MB
- **Audio Encoder**: ~5K params, ~50 MB
- **Diffusion Model**: ~4K params, ~2 MB
- **Audio Decoder**: ~5K params, ~50 MB
- **Total**: ~2-3M params, ~150-200 MB

### Key Hyperparameters
```python
# Audio
SAMPLE_RATE = 16000  # Hz
AUDIO_DURATION = 10  # seconds
AUDIO_LENGTH = 160000  # samples

# Encoder/Decoder
LATENT_DIM = 8  # channels
LATENT_TIME_STEPS = 20  # after 8x compression

# Training
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
GRADIENT_ACCUMULATION_STEPS = 4  # Simulate batch=4
DIFFUSION_STEPS_TRAIN = 1000
DIFFUSION_STEPS_INFER = 4

# Data
DATASET_SIZE = 100-500  # samples
TRAIN_SPLIT = 0.9
VAL_SPLIT = 0.1
```

---

## ✅ Verification Checklist

After each task, we'll verify:
- [ ] No errors during execution
- [ ] Output shapes are correct
- [ ] Memory usage < 80%
- [ ] Models save/load properly
- [ ] Unit tests pass (if written)

---

## 🎓 Learning Points

Each phase teaches:

**Phase 1**: Project setup and dependencies
**Phase 2**: How autoencoders compress information
**Phase 3**: Text embeddings for conditioning
**Phase 4**: Diffusion model fundamentals
**Phase 5**: End-to-end training loops
**Phase 6**: Inference and generation
**Phase 7**: Creating user interfaces

---

**Last Updated**: November 18, 2025
**Status**: ✅ Task-based structure ready
**Next**: Start with Task 1.1
