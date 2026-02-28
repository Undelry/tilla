# Contributing to undelry-cl

## Development Setup

```bash
git clone <repo-url>
cd undelry-cl
pip install -e ".[dev]"
```

## Running Tests

```bash
python -m pytest tests/         # requires pytest
python -m unittest discover tests/  # stdlib alternative
```

## Code Style

- Python 3.10+ type hints (`list[str]`, `dict[str, int]`, `X | None`)
- `from __future__ import annotations` in all modules
- Docstrings for public API classes and methods

## Adding a New Adapter

1. Create `src/adapters/<domain>/model.py` with your model class
2. Ensure the model has `nn.Linear` layers targetable by LoRA
3. Add `get_lora_config_for_<domain>()` returning a PEFT config dict
4. Create an experiment script in `experiments/` following the pattern of `eeg_cross_subject.py`
5. Add tests in `tests/`

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-change`)
3. Write tests for new functionality
4. Ensure all tests pass
5. Submit a pull request with a clear description
