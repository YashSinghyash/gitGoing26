# Intermediate ML Starter (scikit-learn)

Minimal ML project with a tiny synthetic dataset, train/eval script, and a basic test.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train
```bash
python -m src.train
```

## Notes
- Data is synthetic; see `src/data.py`.
- Model is a small Logistic Regression; see `src/model.py`.
- Tests: `pytest`.