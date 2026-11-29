# Water Quality Classifier: Gaussian Naive Bayes in Python

[![Tests](https://github.com/nudarofficial/water-quality-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/nudarofficial/water-quality-classifier/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-GaussianNB-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small, readable **machine learning project** that classifies drinking water samples as **Safe** or **Not Safe** from three common water quality measurements: **pH**, **turbidity** and **total dissolved solids (TDS)**. It uses a **Gaussian Naive Bayes** classifier from **scikit-learn** and runs in seconds.

The project shows the full supervised learning workflow on one small dataset: load the data, split it into training and test sets, train the model, measure accuracy, and predict new samples.

![Scatter plot of the 30 water samples: turbidity on the x-axis, TDS on the y-axis, Safe in green and Not Safe in red](assets/samples_scatter.svg)

## Contents

- [Project overview](#project-overview)
- [Technologies](#technologies)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [License](#license)

## Project overview

Water testing compares measured values against acceptable limits. When many samples need checking, a model that has learned the pattern from labelled examples can sort them quickly. This project frames that as a **binary classification** problem:

| Item | Value |
|---|---|
| Problem type | Supervised learning, binary classification |
| Inputs (features) | pH, turbidity (NTU), TDS (mg/L) |
| Output (label) | `1` = Safe, `0` = Not Safe |
| Model | Gaussian Naive Bayes (`sklearn.naive_bayes.GaussianNB`) |
| Evaluation | Accuracy on a held-out test set |

## Technologies

- **Python 3.10+**
- **scikit-learn**: `GaussianNB`, `train_test_split`, `accuracy_score`
- **pytest** and **GitHub Actions**: automated tests

## Dataset

[`data/water_samples.csv`](data/water_samples.csv) has **30 samples**, 15 Safe and 15 Not Safe.

| Column | Meaning | Unit |
|---|---|---|
| `ph` | How acidic or basic the water is | pH scale |
| `turbidity_ntu` | How cloudy the water is | NTU |
| `tds_mg_l` | Total dissolved solids (salts and minerals) | mg/L |
| `label` | `1` = Safe, `0` = Not Safe | – |

**This is a synthetic, illustrative dataset, not laboratory data.** Each sample was labelled with a simple rule based on World Health Organization (WHO) drinking water guidance on how water looks and tastes. A sample is **Safe** only if all three values are inside these limits:

| Feature | Safe limit | Basis |
|---|---|---|
| pH | 6.5 to 8.5 | Commonly used acceptable range. WHO sets no health-based guideline value for pH. |
| Turbidity | below 4 NTU | WHO notes turbidity above 4 NTU can be visible to the eye. |
| TDS | below 600 mg/L | WHO notes water below about 600 mg/L generally tastes good. |

Source: WHO, *Guidelines for drinking-water quality*, 4th edition incorporating the 1st and 2nd addenda (2022).

In this project, "Safe" means "acceptable on these three measurements". It is not a full safety assessment, which would also need microbial and chemical testing.

## Methodology

1. **Load the data** from the CSV file into features `X` (pH, turbidity, TDS) and labels `Y`.
2. **Split the data** with `train_test_split`: 70% training (21 samples), 30% test (9 samples), `random_state=42` so results repeat.
3. **Train** a `GaussianNB` model. It learns how common each class is, plus the mean and variance of each feature within each class.
4. **Evaluate** on the test set with `accuracy_score`.
5. **Predict** new samples the model has never seen.

### Why Gaussian Naive Bayes?

Naive Bayes uses Bayes' theorem to estimate the probability of each class and picks the more likely one:

```
P(Class | Features) ∝ P(Class) × P(pH | Class) × P(Turbidity | Class) × P(TDS | Class)
```

- **Naive:** it treats the features as independent given the class, so each one is scored on its own and the results are multiplied.
- **Gaussian:** it models each feature in each class as a normal (bell-shaped) distribution.
- **Good fit here:** the features are continuous numbers on very different scales (pH around 7, TDS in the hundreds). Because each feature is modelled separately, no scaling is needed. A distance-based model such as KNN would need scaling first. It is also fast and works with small datasets.

## Results

Output of `python src/water_quality_classifier.py` (scikit-learn 1.9.1):

```text
Dataset: 30 samples | train: 21 | test: 9
Actual results    : [0, 0, 0, 0, 1, 1, 0, 0, 1]
Predicted results : [0, 0, 0, 0, 1, 1, 0, 0, 1]
Accuracy: 100.0 %

Sample 1: pH=7.2, Turbidity=0.8 NTU, TDS=300 mg/L -> Safe
Sample 2: pH=5.6, Turbidity=7.5 NTU, TDS=1000 mg/L -> Not Safe
Sample 3: pH=8.1, Turbidity=2.8 NTU, TDS=480 mg/L -> Safe
```

- **Test accuracy: 100% (9 of 9 test samples correct).** The test set had 3 Safe and 6 Not Safe samples.
- **Why so high:** the two classes are clearly separated in this dataset. For example, Safe samples have turbidity from 0.3 to 3.0 NTU, while Not Safe samples range from 4.5 to 12.0 NTU (see the plot above). Treat this as a demonstration on clean synthetic data, not as expected performance on real measurements.
- **New samples:** all three predictions agree with the labelling rule, including sample 3, which sits close to the pH limit.

## Installation

```bash
git clone https://github.com/nudarofficial/water-quality-classifier.git
cd water-quality-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train, evaluate and classify the three example samples:

```bash
python src/water_quality_classifier.py
```

Classify your own sample (pH, turbidity in NTU, TDS in mg/L):

```bash
python src/water_quality_classifier.py --sample 6.0 4.5 700
```

The last line of the output gives the verdict:

```text
Sample 1: pH=6, Turbidity=4.5 NTU, TDS=700 mg/L -> Not Safe
```

Regenerate the dataset plot:

```bash
python src/plot_samples.py
```

Run the tests:

```bash
pip install pytest
pytest
```

Use it from Python:

```python
import sys; sys.path.insert(0, "src")
from water_quality_classifier import load_data, train_model, classify

X, Y = load_data()
model, y_test, y_pred, accuracy = train_model(X, Y)
print(classify(model, [[7.0, 1.0, 300]]))   # ['Safe']
```

## Project structure

```text
water-quality-classifier/
├── data/
│   └── water_samples.csv          # 30 labelled samples
├── src/
│   ├── water_quality_classifier.py  # load, train, evaluate, predict
│   └── plot_samples.py            # dataset scatter plot (SVG, no extra libraries)
├── tests/
│   └── test_classifier.py         # dataset, accuracy and prediction tests
├── assets/
│   └── samples_scatter.svg
├── .github/workflows/tests.yml    # CI: runs tests on every push
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations

- The dataset is **small (30 samples) and synthetic**, so the 100% accuracy does not show how the model would do on real data.
- Only three features are used. Real water safety also depends on bacteria, heavy metals, nitrates and other contaminants.
- Naive Bayes assumes the features are independent and normally distributed within each class. Real water chemistry may not follow these assumptions.
- This is a learning and demonstration project, **not a substitute for laboratory water testing**.

## License

Released under the [MIT License](LICENSE).

---

**Keywords:** water quality classification, water potability prediction, Gaussian Naive Bayes, Naive Bayes classifier, scikit-learn, supervised learning, binary classification, machine learning project in Python, pH, turbidity, TDS, environmental data science.
