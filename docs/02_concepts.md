# Step 2: Loading Data, Exploring It, and Splitting It Safely

Read this first, then work through `notebooks/02_eda.ipynb`. Self-check questions are at the bottom.

---

## 1. Why EDA comes before any model

**Exploratory Data Analysis (EDA)** means getting to know your data before trusting any model trained on it. In this project it has three jobs:

1. **Know what "normal" looks like.** You can't recognize a suspicious label until you know what typical rows look like.
2. **Find problems that break models or evaluations:** missing values, duplicates, imbalanced classes, redundant columns.
3. **Form hypotheses about where label noise lives.** Which groups or classes look messy? You'll test these hypotheses in Steps 4–5.

> **Rule of thumb:** every surprising number in EDA should become either a *decision* ("we drop duplicates because…") or a *question* ("are missing occupations more often mislabeled?"). Write both down. They become your writeup.

---

## 2. The dataset: Adult (Census Income)

| | |
|---|---|
| **Source** | Extracted from the 1994 US Census by Ronny Kohavi and Barry Becker, published on the UCI repository (1996) |
| **Task** | Binary classification: does a person earn **more than $50K/year**? |
| **Size** | 48,842 rows (48,790 after removing exact duplicates), 14 features |
| **Features** | 6 numeric (age, hours-per-week, …), 8 categorical (occupation, education, …) |

**Why this dataset?** It's one of the most-used tabular benchmarks in ML, so finding label problems in it is a meaningful result. It's also small enough to train models in seconds.

### Things to know about the columns

- **`fnlwgt` ("final weight")** isn't a property of the person. It's a census *sampling weight*: roughly how many people in the US population this row represents. It's nearly unique per row, which matters for duplicate detection (Section 6). Whether to use it as a feature is a judgment call; most people drop it. We'll decide in Step 3.
- **`education` and `education-num`** encode the same information: each education level maps to exactly one number. Redundant columns don't hurt tree models much, but you should notice them.
- **Missing values** are in `workclass`, `occupation` and `native-country`. In the original files they were stored as `"?"`. OpenML converts them to proper missing values.

### Ethics note (include this in your writeup)

The dataset includes **sex, race and native country**, and the >50K rate differs a lot between groups (about 11% for women vs. 30% for men in this data). That reflects 1994 labor-market inequality, not anything about individuals. A model trained on it will learn those patterns. Also, $50K in 1994 dollars is a different threshold from $50K today.

**Possible extension:** does cleanlab flag label errors at different rates for different groups? If annotation or recording quality varied by group, that would be a fairness-relevant finding.

---

## 3. Class imbalance and the accuracy paradox

About **76%** of people earn ≤50K, and **24%** earn >50K. That's moderate imbalance.

**The accuracy paradox:** a "model" that *always predicts ≤50K* gets ~76% accuracy while learning nothing. So:

- **Always compute the majority-class baseline first.** Any model has to beat it to be worth anything.
- Accuracy hides how well the minority class is handled. In Step 3 you'll use metrics that don't: **balanced accuracy**, **F1**, **ROC-AUC** and **precision/recall** per class.

**Why imbalance matters for label noise specifically:**
- Flipping 2% of the *majority* class into the minority adds about 0.02 × 76% ≈ 1.5% of the data as fake positives. The >50K class is only 24% of the data, so about **6% of its examples** (1.5 / 25.5) would now be fake. A "small" 2% noise rate becomes a large one for the minority class. **Noise hurts small classes more.**
- Remember per-class thresholds from Step 1: the model is usually less confident about the minority class, which is exactly why confident learning doesn't use a fixed cutoff.

---

## 4. Missing values: why they're missing matters

Statisticians distinguish three kinds of missingness:

| Type | Meaning | Example |
|---|---|---|
| **MCAR** (missing completely at random) | Missingness has nothing to do with anything | A form got coffee spilled on it |
| **MAR** (missing at random) | Missingness depends on *other observed* columns | Older respondents skip the occupation question more often |
| **MNAR** (missing not at random) | Missingness depends on the *missing value itself* | People without a job leave "occupation" blank |

**Why it matters:** if missingness is informative (MAR or MNAR), then **"is missing" is itself a useful feature**. Dropping those rows throws away signal and biases your data. In the notebook you'll check whether rows with missing `occupation` have a different >50K rate. If they do, missingness isn't random.

**Our plan (implemented in Step 3):** for categorical columns, treat missing as its own category, `"Missing"`. It's simple, works with every model, and keeps the signal.

---

## 5. The train/test split

### Why hold out a test set at all?

A model's score on data it trained on tells you how well it *memorized*, not how well it *generalizes*. The test set simulates new, unseen data. **Its value depends entirely on it staying unseen**, which means it's not used for training, for tuning, or for any decisions.

### Our choices, and why

| Choice | What we did | Why |
|---|---|---|
| **Size** | 80% train / 20% test (39,032 / 9,758 rows) | ~9.8k test rows gives tight estimates. Example: at ~85% accuracy, the 95% confidence interval is about ±0.7% (`1.96 × √(0.85×0.15/9758) ≈ 0.007`) |
| **Stratified** | Same >50K rate (23.94%) in both | With random luck, a non-stratified split could tilt class balance and shift every metric |
| **Fixed seed** (42) | `random_state=42` | Same split every time anyone runs it |
| **Saved to a file** | `splits/adult_seed42.json`, committed to git | The seed alone isn't enough: a future library version could split differently. The file is the permanent record of which rows are test rows |
| **No validation set** | Use **cross-validation** on train instead (Step 3) | CV reuses the training data efficiently for model selection, so the test set is touched once at the end |

### The twist in *this* project

Normally the test set is untouchable ground truth. Our project's whole premise is that **labels might be wrong, including test labels**. So the plan is:

- Steps 3–5: work **only on the training set**. Find label errors there with cross-validation.
- Step 6: evaluate on the test set, then ask what happens if the test labels themselves are cleaned. That's the "noisy test set trap" from Step 1, Q5.

---

## 6. Data leakage

**Data leakage** happens when information that wouldn't be available at prediction time sneaks into training or evaluation. The result is scores that look great and are false. It's the most common way ML projects fool themselves.

| Type | What happens | How we guard against it |
|---|---|---|
| **Train–test contamination** | The same (or nearly the same) row is in both train and test, so the model is tested on something it already saw | Drop exact duplicates **before** splitting (`load_adult` does this) |
| **Preprocessing leakage** | Fitting an imputer, scaler or encoder on the *full* data before splitting, so test statistics leak into training | Fit all preprocessing **inside** a scikit-learn `Pipeline`, on training folds only (Step 3) |
| **Target leakage** | A feature is derived from the target or only known afterward. Classic example: a hospital model using "received antibiotics" to predict pneumonia | Ask of every column: *would I know this at prediction time?* Adult has no obvious case. Always ask anyway |
| **Selection leakage** | Trying many models or settings and picking the one with the best *test* score, so the test score becomes optimistic | Choose models with CV on train; look at test once |

### Duplicates: what they tell you

The raw data has **52 exact duplicate rows**: identical in all 14 features *and* the label. Because `fnlwgt` is nearly unique per person, an exact match including `fnlwgt` is almost certainly **the same record entered twice**, not two different people. Drop them.

Even more interesting: some rows are identical in **all 14 features but have different labels**. When that happens, one of two things is true:

1. **At least one label is wrong.** This is label noise you can see without any model.
2. **The features don't capture everything** that determines income. Two people *can* match on every column and still earn different amounts. This is called **irreducible error** (or Bayes error): no model, however good, can get these right.

We keep these rows. They're exactly what this project studies, and you'll see whether cleanlab flags them in Step 4.

---

## 7. Self-check questions

1. A model gets 77% accuracy on Adult. Is that good? What should you compare it against, and which other metric would you look at?
2. Rows with missing `occupation` have a very different >50K rate from rows that have one. Is the missingness MCAR, MAR or MNAR (or can't you tell)? What does that imply about dropping those rows?
3. Why must duplicates be removed **before** the split, not after?
4. You standardize `age` using the mean and std of the *whole* dataset, then split. Is that leakage? How big a problem would it be here, and why does the habit still matter?
5. Two rows match on every feature but have different labels. Give one explanation that means *label noise* and one that means *irreducible error*. Could cleanlab tell the difference?

<details>
<summary>Answers (try first!)</summary>

1. Barely. The majority-class baseline is ~76%, so 77% is only 1 point better than predicting "≤50K" for everyone. Look at balanced accuracy, or recall/F1 on the >50K class, to see whether the model finds the minority class at all.
2. You can't be fully sure from observed data alone, but it's **not MCAR**: missingness is clearly related to the outcome. It could be MAR (explained by other columns, e.g. people not in the workforce) or MNAR. Either way, dropping those rows would remove a non-random group, biasing the training data and the evaluation. Keep them and let the model use "is missing" as information.
3. If you split first, one copy of a duplicate can land in train and the other in test. The model is then tested on a row it trained on, which inflates the test score. Removing them first makes that impossible.
4. Yes, technically: test-set statistics influenced the transformation applied to the training data. Here the effect is tiny (with ~49k rows, the mean of `age` barely moves). But with small data, or transforms like target encoding, the same mistake can badly inflate scores. Pipelines make the correct habit automatic.
5. Noise: the census taker ticked the wrong income box for one of them. Irreducible error: two people with identical recorded attributes genuinely earn different amounts (one got a bonus, one works in a pricier city). **cleanlab can't tell the difference** from features and labels alone. That's why Step 5 is a manual review, and why "flagged" should be described as "likely error or ambiguous" in the writeup.

</details>
