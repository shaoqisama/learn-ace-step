# 💻 Development Guide

A quick reference for common development tasks while implementing Nano ACE-Step.

## 🚀 Daily Workflow

### Morning: Start coding
```bash
# Navigate to project
cd learn-ace-step

# Activate venv (optional, shown for clarity)
source .venv/bin/activate

# Or just use uv run (recommended)
uv run python train.py
```

### During coding: Common tasks
```bash
# Run your script
uv run python src/audio/encoder.py

# Run Jupyter for interactive development
uv run jupyter notebook

# Run tests to verify changes
uv run pytest tests/ -v

# Check code quality
uv run black src/
uv run ruff check src/
```

### End of day: Commit progress
```bash
git add .
git commit -m "feat: implement audio encoder"
git push
```

---

## 📦 Dependency Management

### Adding packages during development
```bash
# Add a regular dependency
uv add package_name

# Add a dev-only dependency (testing, linting, notebooks)
uv add --group dev pytest

# Add with specific version
uv add numpy==1.24.0

# Remove a dependency
uv remove numpy
```

### Update dependencies
```bash
# Update lock file (after manual pyproject.toml edits)
uv lock

# Install all including dev dependencies
uv sync
```

### Freeze requirements (for reproducibility)
```bash
# Export to requirements.txt
uv pip compile pyproject.toml -o requirements.txt
```

---

## 🧪 Testing

### Run all tests
```bash
# Verbose output
uv run pytest tests/ -v

# With coverage report
uv run pytest tests/ --cov=src

# Generate HTML coverage report
uv run pytest tests/ --cov=src --cov-report=html
# Open htmlcov/index.html in browser
```

### Run specific tests
```bash
# Single test file
uv run pytest tests/test_encoder.py

# Single test function
uv run pytest tests/test_encoder.py::test_encoder_output_shape

# Tests matching a pattern
uv run pytest -k "test_audio" -v
```

### Test-driven development
```bash
# Create test first in tests/test_feature.py
# Run test (it fails)
uv run pytest tests/test_feature.py

# Implement feature in src/
# Run test again (it passes)
uv run pytest tests/test_feature.py

# Verify all tests still pass
uv run pytest
```

---

## 📓 Jupyter Notebooks

### Launch Jupyter
```bash
# From project root
uv run jupyter notebook

# Specify port
uv run jupyter notebook --port 8888

# Run notebook from command line (non-interactive)
uv run jupyter nbconvert --to notebook --execute notebook.ipynb
```

### Notebook best practices for this project
- One notebook per phase (01_explore_data.ipynb, etc.)
- Clear markdown cells explaining concepts
- Use `%matplotlib inline` for plots
- Save outputs but don't commit them
- Clean outputs before committing: `Kernel → Restart & Clear Output`

---

## 🔍 Code Quality

### Format code with Black
```bash
# Format all files in src/
uv run black src/

# Format specific file
uv run black src/audio/encoder.py

# Check what would change (dry-run)
uv run black --check src/
```

### Lint code with Ruff
```bash
# Check all files
uv run ruff check src/

# Fix auto-fixable issues
uv run ruff check --fix src/

# Specific file
uv run ruff check src/audio/encoder.py
```

### Type checking
```bash
# Type check entire project
uv run mypy src/

# Type check specific module
uv run mypy src/audio/encoder.py

# Verbose output
uv run mypy src/ --verbose
```

### All checks at once
```bash
# Create a script or use this in CI
uv run black src/
uv run ruff check --fix src/
uv run pytest tests/
uv run mypy src/
```

---

## 📊 Monitoring & Debugging

### GPU monitoring
```bash
# Watch GPU usage (NVIDIA)
watch -n 1 nvidia-smi

# Or use built-in PyTorch
uv run python -c "
import torch
print(f'GPU Available: {torch.cuda.is_available()}')
print(f'GPU Count: {torch.cuda.device_count()}')
print(f'GPU Name: {torch.cuda.get_device_name(0)}')
print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')
"
```

### Memory profiling
```bash
# Install memory profiler
uv add --group dev memory-profiler

# Profile a function
uv run python -m memory_profiler script.py
```

### Speed profiling
```bash
# Install profiler
uv add --group dev py-spy

# Profile your script
uv run py-spy record -o profile.svg -- python train.py
```

---

## 📝 Logging

### Use Python logging for debugging
```python
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Use in your code
logger.info("Starting training")
logger.warning("Learning rate is high")
logger.error("GPU out of memory")
```

### Using Weights & Biases for experiment tracking
```bash
# Install wandb
uv add wandb

# Login
uv run wandb login

# Use in your code
import wandb
wandb.init(project="nano-ace-step")
wandb.log({"loss": 0.5, "epoch": 1})
```

---

## 🐛 Debugging

### Interactive debugging
```bash
# Using pdb (Python debugger)
uv run python -m pdb script.py

# Or add breakpoint in code:
# breakpoint()  # Python 3.7+
```

### Using ipdb (better pdb)
```bash
# Install ipdb
uv add --group dev ipdb

# Add to code
from ipdb import set_trace
set_trace()  # Execution pauses here
```

### Jupyter debugging
```bash
# In Jupyter cell, use %debug magic
%debug  # After exception
%pdb on  # Auto-enter debugger on exceptions
```

---

## 🔄 Version Control Best Practices

### Commit messages
```bash
# Feature implementation
git commit -m "feat: implement audio encoder"

# Bug fix
git commit -m "fix: correct decoder output shape"

# Documentation
git commit -m "docs: add encoder architecture explanation"

# Code quality
git commit -m "refactor: simplify diffusion sampling logic"

# Testing
git commit -m "test: add encoder reconstruction tests"
```

### Work with branches
```bash
# Create feature branch
git checkout -b feat/audio-encoder

# Make changes, commit, push
git push origin feat/audio-encoder

# Create pull request on GitHub, get review

# Merge to main after review
git checkout main
git merge feat/audio-encoder
```

### Undo changes
```bash
# Undo last commit (keep changes)
git reset --soft HEAD~1

# Undo and discard changes
git reset --hard HEAD~1

# Stash current work
git stash
git stash pop  # Restore later
```

---

## 📚 Documentation

### Docstring style for this project
```python
def encode_audio(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """
    Encode audio waveform into latent representation.

    Args:
        audio: Input waveform tensor of shape (batch, length)
        sample_rate: Sample rate of audio in Hz

    Returns:
        Latent tensor of shape (batch, latent_dim, time_steps)

    Example:
        >>> audio = torch.randn(2, 16000)  # 1 second at 16kHz
        >>> latent = encode_audio(audio, 16000)
        >>> latent.shape
        torch.Size([2, 32, 250])
    """
```

### README sections
- Overview (what it does)
- Installation (how to set up)
- Usage (how to run it)
- Architecture (how it works internally)
- Results (what it achieves)
- Contributing (how to improve)

---

## 🚨 Common Issues

### Import errors
```bash
# Solution: Ensure venv is activated or use uv run
uv run python -c "import torch"

# Check Python path
uv run python -c "import sys; print(sys.path)"
```

### GPU out of memory
```python
# Reduce batch size
batch_size = 8  # Instead of 16

# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Use mixed precision
import torch
from torch.cuda.amp import autocast
with autocast():
    output = model(input)

# Move model to CPU for inference
model = model.cpu()
```

### Slow training
```python
# Use torch.compile (PyTorch 2.0+)
model = torch.compile(model)

# Use faster schedulers
from torch.optim import AdamW
optimizer = AdamW(lr=0.001)

# Use distributed training
python -m torch.distributed.launch --nproc_per_node=2 train.py
```

---

## 📖 Quick Reference

| Task | Command |
|------|---------|
| Setup | `uv sync` |
| Run code | `uv run python script.py` |
| Tests | `uv run pytest tests/ -v` |
| Notebooks | `uv run jupyter notebook` |
| Format | `uv run black src/` |
| Lint | `uv run ruff check --fix src/` |
| Type check | `uv run mypy src/` |
| Add package | `uv add package_name` |
| GPU info | `nvidia-smi` or `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"` |

---

## 🎯 Phase-Specific Tips

### Phase 2 (Audio)
- Use `librosa` for audio analysis and visualization
- Create test audio files in `data/` folder
- Write simple tests for encoder reconstruction quality

### Phase 3 (Text)
- Use HuggingFace Hub to test different text encoders
- Create sample prompts for testing
- Verify embedding dimensions match diffusion model

### Phase 4 (Diffusion)
- Start with simple noise schedules (linear, cosine)
- Log noise predictions during training
- Use smaller datasets for debugging

### Phase 5 (Training)
- Use Weights & Biases for tracking metrics
- Save checkpoints frequently
- Monitor GPU memory usage

### Phase 6 (Inference)
- Benchmark generation speed with different step counts
- Test on various prompt types
- Generate samples for qualitative evaluation

### Phase 7 (UI)
- Use Gradio Blocks for more control
- Add output visualizations (spectrograms, waveforms)
- Include parameter explanations in tooltips

---

**Last Updated**: November 18, 2025
