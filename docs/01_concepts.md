# Step 1: Concepts You Need Before Writing Any Code

Read this before Step 2. Every later step builds on the ideas here. Self-check questions are at the bottom.

---

## 1. What is label noise?

In supervised learning, each example is a pair `(x, y)`: the input and its label. We usually treat `y` as ground truth.
But labels come from people (crowdworkers, doctors, scraped metadata) or automated rules, and they make mistakes.

**Label noise** means the label we *observe* (`ỹ`, "y-tilde") differs from the *true* label (`y*`).

### Three kinds of noise (from easiest to hardest)

| Type | What it means | Example |
|---|---|---|
| **Uniform (symmetric)** | Any label can flip to any other with equal probability, regardless of class or input | A buggy script randomly shuffles 5% of labels |
| **Class-conditional** | The flip probability depends on the *true class* | Annotators often confuse "wolf" with "husky", but rarely "wolf" with "car" |
| **Instance-dependent** | The flip probability depends on the *specific example* | A blurry, ambiguous image is more likely mislabeled than a clear one |

Real-world noise is mostly class-conditional plus instance-dependent. **This matters later:** the method we use (confident learning) is *theoretically* justified under class-conditional noise. Instance-dependent noise breaks that assumption, which is a limitation to state honestly in your writeup.

### The noise transition matrix

Class-conditional noise is described by a matrix **T**, where

```
T[i][j] = P(observed label = i | true label = j)
```

Each **column** sums to 1 (given the true class, the label lands *somewhere*). With perfect labels, T is the identity matrix.

Example with 2 classes and 10% of spam mislabeled as ham:

```
                 true spam   true ham
observed spam      0.90        0.00
observed ham       0.10        1.00
```

In Step 7 you'll *create* noise by choosing a T, and then check whether cleanlab can recover it.

---

## 2. Why label noise matters (two separate problems)

### Problem A: Noise in the training set → worse models

Deep networks can memorize *anything*. Zhang et al. (2017) showed that standard image networks reach ~100% training accuracy on labels that were **completely random**.
So a flexible model doesn't "ignore" wrong labels; it learns them, which hurts generalization.

Simpler models (logistic regression) can't memorize as easily, so they're sometimes *more* robust to noise.
That's one of the hypotheses you'll test in Step 7.

### Problem B: Noise in the test set → wrong conclusions

This one is subtler and more important for research. Northcutt, Athalye & Mueller (2021) estimated that 10 widely used benchmark **test sets** have, on average, at least ~3.3% label errors.
When they evaluated models on *corrected* test labels, **some model rankings flipped**. A model that looked better on the noisy test set could be worse on the true labels.

> **Key insight:** If your test set is noisy, your accuracy number measures "agreement with the labelers", not "correctness." Keep this in mind in Step 6.

---

## 3. Confident learning: how cleanlab finds errors

**Confident learning** (Northcutt, Jiang & Chuang, 2021) is the algorithm inside `cleanlab`. The core idea is simple:

> If a good model is *confident* that an example belongs to class B, but it's labeled A, the label is suspicious.

The details are what make it work well. Here they are piece by piece.

### 3.1 Predicted probabilities must be *out-of-sample*

We need a model's predicted probability `p̂(class | x)` for every example. But if the model was **trained on that example**, it has probably memorized the (possibly wrong) label and will confidently agree with it.
The error becomes invisible.

**Fix: K-fold cross-validation.** Split the data into K folds (e.g., 5). For each fold, train on the other 4 and predict on the held-out one.
Now every example gets a prediction from a model that **never saw its label**.

```
Fold:     [1] [2] [3] [4] [5]
Round 1:  pred train train train train
Round 2:  train pred train train train
...                        → every example predicted exactly once, out-of-sample
```

This is the single most common mistake people make with cleanlab. You'll implement it properly in Step 4.

### 3.2 Per-class confidence thresholds

A naive rule would be "flag it if the predicted probability for the given label is < 0.5." But models are confident to different degrees for different classes. A rare or hard class might average only 0.6 confidence even on *correct* examples.

So confident learning computes a **threshold per class**:

```
t_j = average predicted probability of class j, over all examples LABELED j
```

That's the model's "typical self-confidence" for class j. An example "confidently belongs" to class j if `p̂(j | x) ≥ t_j`.

### 3.3 The confident joint (worked example)

Six emails with out-of-sample probabilities:

| # | Given label | p̂(spam) | p̂(ham) |
|---|---|---|---|
| 1 | spam | 0.95 | 0.05 |
| 2 | spam | 0.80 | 0.20 |
| 3 | spam | 0.15 | 0.85 |
| 4 | ham | 0.10 | 0.90 |
| 5 | ham | 0.20 | 0.80 |
| 6 | ham | 0.85 | 0.15 |

**Thresholds:**
- `t_spam` = mean p̂(spam) over emails labeled spam = (0.95 + 0.80 + 0.15) / 3 = **0.633**
- `t_ham` = mean p̂(ham) over emails labeled ham = (0.90 + 0.80 + 0.15) / 3 = **0.617**

**For each example, which classes clear their threshold?** If several do, take the highest probability. If none do, skip the example.

| # | Given | Clears threshold | Likely true label |
|---|---|---|---|
| 1 | spam | spam (0.95 ≥ 0.633) | spam ✓ |
| 2 | spam | spam (0.80 ≥ 0.633) | spam ✓ |
| 3 | spam | ham (0.85 ≥ 0.617) | **ham ✗** |
| 4 | ham | ham | ham ✓ |
| 5 | ham | ham | ham ✓ |
| 6 | ham | spam (0.85 ≥ 0.633) | **spam ✗** |

**Confident joint C** (rows = given label, columns = likely true label):

```
               likely spam   likely ham
given spam          2             1
given ham           1             2
```

The **diagonal** = labels we trust. The **off-diagonal** = estimated label errors. Emails #3 and #6 get flagged.

### 3.4 From counts to flagged examples

In practice cleanlab then:
1. **Calibrates** C so its totals match the real class counts. This turns it into an estimate of the joint distribution of (given label, true label), and from there the transition matrix T from Section 1.
2. Uses the off-diagonal mass to estimate **how many** errors exist.
3. Ranks examples by a **label quality score** (e.g., the model's confidence in the given label) and flags the worst ones.

You don't need to implement this yourself. But you need to understand it so you can (a) feed it correct inputs, and (b) explain *why* an example was flagged.

### 3.5 What confident learning can't tell you

- **Error vs. ambiguity.** A flagged example might be truly mislabeled, or genuinely ambiguous (is a sarcastic review positive or negative?). That's why Step 5 is a *manual review*.
- **It's only as good as the model.** A weak model gives bad probabilities, which gives bad flags. That's why we build strong baselines first (Step 3).
- **Systematic noise.** If annotators *consistently* mislabel a whole subgroup, the model may learn that pattern and stop flagging it.

---

## 4. Reproducibility (why we set things up this way)

A result nobody can reproduce, including future you, isn't a result. Three habits:

1. **Virtual environment (`.venv`).** It isolates this project's package versions from every other project on your machine. `requirements.txt` records what to install, so anyone can rebuild the same environment.
2. **Random seeds.** Train/test splits, CV folds and model initialization all involve randomness. We fix seeds so runs are repeatable, then later run **multiple** seeds to show results aren't a fluke (Step 7).
3. **Code in `src/`, exploration in `notebooks/`.** Notebooks can run cells out of order and hide state. Anything a result depends on belongs in a plain `.py` file.

---

## 5. Self-check questions

Try to answer these from memory before opening the answers.

1. What's the difference between class-conditional and instance-dependent noise? Give your own example of each.
2. Why do the predicted probabilities given to cleanlab have to be out-of-sample? What happens if they're not?
3. Why does confident learning use a per-class threshold instead of a fixed 0.5?
4. In the worked example, suppose email #3 had p̂(spam) = 0.40, p̂(ham) = 0.60. Recompute `t_spam`. Would #3 still be flagged?
5. Your model gets 92% on a test set with 5% label errors. Name two reasons the model's *true* accuracy could be higher **or** lower than 92%.

<details>
<summary>Answers (try first!)</summary>

1. Class-conditional: the flip rate depends only on the true class (e.g., "cat" photos get labeled "dog" 8% of the time, regardless of which cat). Instance-dependent: it depends on the specific example (e.g., a dark, blurry cat photo is far more likely to be mislabeled than a clear one).
2. A model trained on an example tends to memorize its label, so it confidently agrees even when the label is wrong. Errors become undetectable, and cleanlab flags far too few.
3. Models are confident to different degrees per class, especially for rare or hard classes. A fixed 0.5 would over-flag hard classes and under-flag easy ones. The per-class threshold measures confidence *relative to what's typical* for that class.
4. `t_spam` = (0.95 + 0.80 + 0.40) / 3 = 0.717. For #3: p̂(spam) = 0.40 < 0.717 and p̂(ham) = 0.60 < 0.617, so **no class clears its threshold**. #3 isn't counted in the confident joint, so it's not confidently flagged. Small changes in model confidence change what gets caught. That's why model quality matters.
5. **Higher:** some of the model's "mistakes" are cases where the model is right and the label is wrong. **Lower:** some "correct" predictions match a *wrong* label (the model learned the same bias as the annotators). Accuracy on noisy labels measures agreement, not truth.

</details>

---

## References (worth skimming, not memorizing)

- Zhang et al., 2017. *Understanding deep learning requires rethinking generalization.* ICLR. (Networks memorize random labels.)
- Northcutt, Jiang & Chuang, 2021. *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR. (The algorithm.)
- Northcutt, Athalye & Mueller, 2021. *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks.* NeurIPS Datasets & Benchmarks. (Why test-set noise matters.)
