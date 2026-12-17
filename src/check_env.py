"""
Step 1 sanity check.

1. Confirms every package in requirements.txt imports, and prints its version.
2. Reproduces the hand-worked "confident joint" example from docs/01_concepts.md
   using cleanlab, so you can see the theory and the library agree.

Run:  python src/check_env.py
"""

import importlib
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: are the packages installed?
# ---------------------------------------------------------------------------
PACKAGES = ["numpy", "pandas", "sklearn", "xgboost", "cleanlab", "matplotlib"]

print(f"Python {sys.version.split()[0]}")
missing = []
for name in PACKAGES:
    try:
        module = importlib.import_module(name)
        print(f"  OK  {name:<11} {getattr(module, '__version__', '?')}")
    except ImportError:
        print(f"  MISSING  {name}")
        missing.append(name)

if missing:
    sys.exit(f"\nInstall missing packages with: pip install -r requirements.txt")

# ---------------------------------------------------------------------------
# Part 2: the worked example from docs/01_concepts.md, section 3.3
# ---------------------------------------------------------------------------
from cleanlab.count import compute_confident_joint  # noqa: E402

# Classes are integers: 0 = spam, 1 = ham.
CLASS_NAMES = ["spam", "ham"]

# The labels we were GIVEN (possibly wrong).
labels = np.array([0, 0, 0, 1, 1, 1])

# Out-of-sample predicted probabilities, one row per email: [p(spam), p(ham)].
# In the real project these come from cross-validation (Step 4).
pred_probs = np.array([
    [0.95, 0.05],
    [0.80, 0.20],
    [0.15, 0.85],  # labeled spam, model thinks ham  -> suspicious
    [0.10, 0.90],
    [0.20, 0.80],
    [0.85, 0.15],  # labeled ham, model thinks spam  -> suspicious
])

# Per-class thresholds: mean predicted prob of class j among examples labeled j.
thresholds = [pred_probs[labels == j, j].mean() for j in range(2)]
print("\nPer-class thresholds (computed by hand):")
for name, t in zip(CLASS_NAMES, thresholds):
    print(f"  t_{name} = {t:.3f}")

# calibrate=False gives the raw counts, matching what we computed on paper.
# (By default cleanlab rescales them; see docs section 3.4.)
cj = compute_confident_joint(labels, pred_probs, calibrate=False)

print("\nConfident joint from cleanlab (rows = given label, cols = likely true label):")
print(f"{'':>12}" + "".join(f"likely {n:<6}" for n in CLASS_NAMES))
for i, name in enumerate(CLASS_NAMES):
    print(f"given {name:<6}" + "".join(f"{int(c):^13}" for c in cj[i]))

expected = np.array([[2, 1], [1, 2]])
assert np.array_equal(cj, expected), f"Expected {expected.tolist()}, got {cj.tolist()}"
print("\nMatches the hand calculation. Environment is ready for Step 2.")
