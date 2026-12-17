# How Dirty Are Popular Datasets, and Does It Matter?

> **Status:** Step 2 of 8 (data loading + EDA). The headline finding goes here once we have one.

## Research question

1. **How many labels are wrong** in a few well-known public datasets?
2. **Does fixing them matter?** Does cleaning change model accuracy, or which model looks "best"?
3. **Which models are robust?** When we deliberately corrupt labels (5% / 10% / 20%), which model types degrade gracefully and which collapse?

## Roadmap (we do one step at a time)

| Step | What we do | What you learn | Notes |
|---|---|---|---|
| 1 | Project setup + concept primer | Label noise theory, confident learning, reproducible environments | `docs/01_concepts.md` |
| **2** | Load a dataset + exploratory analysis | EDA, class imbalance, missingness, train/test splits, data leakage | `docs/02_concepts.md`, `notebooks/02_eda.ipynb` |
| 3 | Baseline models with cross-validation | Bias/variance, why baselines matter, CV vs a single split, metrics | |
| 4 | Out-of-sample probabilities + run cleanlab | Why *out-of-sample* matters, the confident joint, ranking label issues | |
| 5 | Manually review flagged examples | Precision of an error detector, annotation guidelines, honest evaluation | |
| 6 | Retrain on cleaned data | The "noisy test set" trap, and how to compare models fairly | |
| 7 | Synthetic noise injection experiment | Noise transition matrices, robustness curves, random seeds, error bars | |
| 8 | Final plots + writeup | Communicating results, limitations, the blog post | |

## Project layout

```
label-noise-audit/
├── README.md          ← you are here (update the headline finding at the end)
├── requirements.txt   ← exact packages the project needs
├── docs/              ← concept notes, one per step (your learning journal)
├── src/               ← reusable Python code (functions, not notebooks)
├── notebooks/         ← exploration and visual checks (added in Step 2)
├── splits/            ← saved train/test split (committed: it defines the test set)
├── data/              ← raw/processed data (git-ignored, re-downloadable)
└── results/           ← figures and metric tables that go in the writeup
```

**Why this split?** Notebooks are great for exploring and terrible for reproducibility (hidden state, out-of-order cells).
So exploration lives in `notebooks/`, but anything you rely on twice moves into `src/` as a function you can import and test.

## Setup (Windows / PowerShell)

The virtual environment lives at a short path (`%USERPROFILE%\.venvs\label-noise-audit`), not inside the project.
Windows limits paths to 260 characters by default, and pip's files overflowed that inside a deeply nested project folder.

```powershell
cd label-noise-audit
python -m venv $env:USERPROFILE\.venvs\label-noise-audit
& $env:USERPROFILE\.venvs\label-noise-audit\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/check_env.py
```

If activation is blocked ("running scripts is disabled"), run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
