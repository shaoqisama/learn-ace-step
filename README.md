# 🎵 ACE-Step Nano: Music Generation Learning Project

A **beginner-friendly, end-to-end implementation** of a music generation system inspired by [ACE-Step](https://github.com/ace-step/ACE-Step), a state-of-the-art foundation model for music generation.

## 🎯 Project Goals

This is a **learning project** designed to help you understand:

1. **Diffusion Models**: How noise scheduling and denoising works for generation
2. **Audio Processing**: Encoding/decoding audio using autoencoders
3. **Text-Audio Conditioning**: How text prompts guide audio generation
4. **End-to-End ML Pipelines**: From data loading to inference
5. **PyTorch & HuggingFace**: Modern deep learning frameworks

## 📚 Learning Approach

- **"Learn by Doing"**: Build components incrementally and test each
- **Well-documented**: Each phase includes theory and implementation
- **Modular Design**: Swap implementations and experiment easily
- **Jupyter Notebooks**: Interactive exploration of concepts

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10+
- `uv` package manager ([install here](https://docs.astral.sh/uv/getting-started/))
- Mac Mini 16GB RAM (this is optimized for that!)

### 2. Setup Environment

```bash
# Clone this repository
git clone <repo-url>
cd learn-ace-step

# Install dependencies using uv
uv sync

# Verify MPS is available (on Mac)
uv run python -c "import torch; print(f'MPS Available: {torch.backends.mps.is_available()}')"
```

### 3. Read the Plan

```bash
# Read the complete implementation roadmap (optimized for Mac Mini)
cat docs/IMPLEMENTATION_PLAN.md

# Or view in editor
code docs/IMPLEMENTATION_PLAN.md
```

### 4. Start Phase 1

Create project structure and follow the implementation plan (Days 1-2)

---

## 📁 Project Structure

```
learn-ace-step/
├── docs/                       # Documentation & learning materials
│   ├── IMPLEMENTATION_PLAN.md  # 15-day implementation roadmap
│   ├── UV_GUIDE.md            # How to use uv for this project
│   ├── ARCHITECTURE.md         # (To be created) Detailed architecture
│   └── LEARNING_NOTES.md       # (To be created) Concept explanations
│
├── src/                        # Main source code
│   ├── audio/                 # Audio encoding/decoding
│   ├── text/                  # Text processing & embedding
│   ├── diffusion/             # Diffusion model implementation
│   ├── training/              # Training loops & utilities
│   ├── inference/             # Inference pipeline
│   └── utils/                 # General utilities
│
├── notebooks/                  # Interactive Jupyter notebooks
│   ├── 01_explore_data.ipynb
│   ├── 02_train_encoder.ipynb
│   ├── 03_train_diffusion.ipynb
│   └── 04_inference_demo.ipynb
│
├── data/                       # Data directory (not in git)
│   ├── raw/                   # Raw audio files
│   └── processed/             # Preprocessed data
│
├── checkpoints/               # Model checkpoints (not in git)
│   ├── encoder/
│   ├── diffusion/
│   └── full_model/
│
├── tests/                      # Unit tests
│   ├── test_encoder.py
│   ├── test_diffusion.py
│   └── test_pipeline.py
│
├── pyproject.toml             # Project dependencies (uv)
├── uv.lock                    # Dependency lock file
├── .gitignore                 # Git ignore rules
├── train.py                   # Training entry point
├── infer.py                   # Inference entry point
└── README.md                  # This file
```

---

## 🎓 Implementation Phases

The project is structured as **7 phases over 15 days**:

| Phase | Topic | Duration |
|-------|-------|----------|
| 1 | Foundation Setup | Days 1-2 |
| 2 | Audio Processing (Encoder/Decoder) | Days 3-4 |
| 3 | Text Encoding & Conditioning | Days 5-6 |
| 4 | Diffusion Model | Days 7-9 |
| 5 | Training Pipeline | Days 10-12 |
| 6 | Inference & Sampling | Days 13-14 |
| 7 | Web Interface (Gradio) | Day 15 |

**👉 Read `docs/IMPLEMENTATION_PLAN.md` for detailed roadmap**

---

## 🛠️ Using `uv` for This Project

`uv` is a **fast Python package manager** that handles:
- Virtual environment creation
- Dependency management (like npm/package.json)
- Python version management

### Common Commands

```bash
# Install all dependencies (creates .venv)
uv sync

# Run Python without activating venv
uv run python script.py

# Run tests
uv run pytest tests/

# Run Jupyter notebook
uv run jupyter notebook

# Add a new package
uv add package_name

# See more commands
uv --help
```

**👉 Read `docs/UV_GUIDE.md` for detailed guide**

---

## 💻 Dependencies

### Core ML Libraries
- `torch`: Deep learning framework
- `transformers`: Pretrained language models
- `torchaudio`: Audio processing

### Audio Processing
- `librosa`: Audio analysis
- `soundfile`: Audio I/O

### Utilities
- `numpy`, `scipy`: Scientific computing
- `tqdm`: Progress bars
- `wandb`: Experiment tracking (optional)

### Web Interface
- `gradio`: Interactive demo interface

### Development
- `pytest`: Testing framework
- `jupyter`: Interactive notebooks
- `black`, `ruff`: Code quality

**See `pyproject.toml` for full list and versions**

---

## 🚀 GPU/CUDA Setup

### NVIDIA GPUs (CUDA 11.8)
```bash
uv pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu118
uv sync
```

### macOS (Metal Performance Shaders)
```bash
uv sync
# Metal automatically used on M1/M2/M3
```

### CPU Only
```bash
uv sync
# Runs on CPU (slower but works)
```

---

## 📖 Key Concepts

### Diffusion Models
Generate images/audio by learning to reverse a noise-to-data process:
1. **Forward Process**: Gradually add noise to real data
2. **Reverse Process**: Learn to remove noise iteratively
3. **Training**: Predict noise at each step
4. **Sampling**: Start from pure noise, denoise to create new samples

### Autoencoders for Audio
Compress audio into a latent space:
- **Encoder**: Audio → Low-dim latents (faster diffusion)
- **Decoder**: Latents → Reconstructed audio

### Text Conditioning
Guide generation using text prompts:
1. Encode text with pretrained model (e.g., BERT)
2. Project embeddings into diffusion model's space
3. Use cross-attention to inject text into audio generation

---

## 📚 Learning Resources

### Papers
- [DDPM: Denoising Diffusion Models](https://arxiv.org/abs/2006.11239)
- [Stable Diffusion (Latent Diffusion)](https://arxiv.org/abs/2112.10752)
- [ACE-Step (Full Model)](https://arxiv.org/abs/2506.00045)
- [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598)

### Tutorials
- [Hugging Face Diffusers](https://huggingface.co/docs/diffusers)
- [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer/) (visual!)
- [Audio Deep Learning](https://github.com/audioset/freesound-datasets)

### Code Examples
- [Hugging Face Diffusers Library](https://github.com/huggingface/diffusers)
- [Score-based Generative Modeling](https://github.com/yang-song/score_based_generative_modeling)

---

## 🤔 FAQ

**Q: Is this a replacement for ACE-Step?**
A: No, this is a **simplified learning version**. It demonstrates core concepts without the full complexity of the production model.

**Q: Can I run this on a laptop?**
A: Yes! The nano version is designed to run on:
- M1/M2/M3 MacBooks (using Metal)
- CPUs (slow but works)
- Consumer GPUs (RTX 3060+)

**Q: How long will this take?**
A: The 7 phases take ~15 days if you follow the roadmap. You can go faster or slower depending on depth.

**Q: Can I use this for music production?**
A: This is a **learning project**, not production-ready. The generated audio quality will be lower than ACE-Step due to simplifications.

**Q: What if I get stuck?**
A: Check the docs folder for concept explanations, read the implementation plan phase-by-phase, and refer to the references section.

---

## 🤝 Contributing

This is a learning project. If you find improvements or errors:
1. Create an issue describing the problem
2. Reference the relevant phase/file
3. Suggest a fix if possible

---

## 📄 License

This project is for educational purposes. See LICENSE for details.

---

## 🎯 Next Steps

1. **Install uv**: https://docs.astral.sh/uv/getting-started/
2. **Setup project**: `uv sync`
3. **Read the plan**: `docs/IMPLEMENTATION_PLAN.md`
4. **Start Phase 1**: Begin with project structure
5. **Follow along**: Complete each phase incrementally

---

**Created**: November 18, 2025
**Status**: Ready for Phase 1 Implementation
**Maintainers**: Learning Team
