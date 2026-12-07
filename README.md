# House Price Prediction: Ames, Iowa

Predicts the sale price of a house in Ames, Iowa (USA, sales 2006–2010) from 8 simple details
(quality, year built, living area, basement area, bathrooms, bedrooms, garage size, lot size):

* **price class**: Low (≤ $140,000), Medium, High (> $190,000)
* **price in dollars** (regression)

Classical ML models (ID3, Naive Bayes, SVM) and a neural network are trained on **one shared pipeline**
(same cleaning, same 60 / 20 / 20 split, same price classes), so all models are compared on the same 289 test houses.

## Dataset

* **Source:** Ames Housing data, compiled by Dean De Cock from Ames City Assessor's Office records.
  De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.*
  Journal of Statistics Education, 19(3). The course file is a reduced version of the Kaggle
  "House Prices: Advanced Regression Techniques" training set.
* **File:** `data/ames_house_prices.csv`: 1450 houses, 10 useful columns (+ `Id`, 3 empty columns).
* **Units:** prices in US dollars, areas in square feet.
* **Not in the data:** location / neighbourhood and sale date. The models must not be used for other cities or countries.

## Repository structure

```
house-price-ai/
├── data/ames_house_prices.csv        raw data
├── src/                              shared code (imported by notebooks and the app)
│   ├── config.py                     settings (split, features, classes)
│   ├── data.py                       load → clean → split → price classes → feature engineering
│   ├── metrics.py                    accuracy, confusion matrix, precision / recall / F1, RMSE / MAE / R²
│   ├── id3.py                        ID3 decision tree (from scratch)
│   ├── naive_bayes.py                Categorical + Gaussian Naive Bayes (from scratch)
│   ├── svm.py                        linear SVM (from scratch), kernel SVM, SVR
│   └── nn.py                         neural network (from scratch): backprop, momentum, L2, early stopping
├── notebooks/
│   ├── 01_classical_ml.ipynb         ID3 + Naive Bayes + SVM, comparison, saves the models
│   ├── 02_neural_network.ipynb       neural network (from scratch + Keras) vs baselines and classical models
│   └── 03_error_analysis.ipynb       where the models go wrong, bias checks, sanity checks, honest price range
├── models/                           trained models used by the app
├── figures/                          charts produced by the notebooks
├── app/streamlit_app.py              Streamlit web app (uses the saved models, trains nothing)
└── requirements.txt
```

## How to run

**Notebooks (locally)**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_classical_ml.ipynb     # Run All
pip install tensorflow                               # only needed for the Keras part of notebook 02
jupyter notebook notebooks/02_neural_network.ipynb
jupyter notebook notebooks/03_error_analysis.ipynb
```

**Google Colab:** open a notebook from GitHub (File → Open notebook → GitHub) and choose Runtime → Run all.
The first cell clones this repository automatically. Colab already has TensorFlow.

**Web app (locally)**

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app loads the trained models from `models/` (saved with scikit-learn 1.9.1). It offers:
* **Predict:** 8 inputs with example houses, the estimated price with an 80% range, the price class with
  probabilities, warnings for unusual or out-of-range inputs, and "Why this price?" (how each detail moves the
  price compared with a typical Ames house).
* **Compare models:** what ID3, both Naive Bayes models, SVM and the neural network say about the same house,
  including the ID3 decision path.
* **About:** data, test results and limitations.

**Deploy (Streamlit Community Cloud, free):** share.streamlit.io → *Create app* → this repository, branch `main`,
main file `app/streamlit_app.py` → Advanced settings → Python 3.12 → *Deploy*.

## Results (test set, 289 houses)

**Price in dollars**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Average price (baseline) | $74,766 | $56,028 | 0.00 |
| Linear regression | $28,187 | $19,118 | 0.858 |
| SVR | $29,043 | $18,989 | 0.849 |
| **Neural network (from scratch)** | **$26,132** | **$17,759** | **0.878** |
| Neural network (Keras, same network) | $27,416 | $18,409 | 0.865 |

**Price class (Low / Medium / High)**

| Model | Test accuracy | Macro F1 |
|---|---|---|
| ID3 decision tree | 0.792 | 0.790 |
| Categorical Naive Bayes | 0.740 | 0.728 |
| Gaussian Naive Bayes | 0.747 | 0.743 |
| SVM (linear, C = 1) | 0.775 | 0.770 |
| Neural network (from scratch) | 0.785 | 0.777 |
| Neural network (Keras, same network) | 0.789 | 0.787 |

Settings of every model were chosen on the validation set; the test set was used once.

## Status

- [x] Shared data pipeline and classical ML models (ID3, Naive Bayes, SVM, SVR)
- [x] Neural network (from scratch + Keras) and comparison
- [x] Error analysis and responsible-AI checks
- [x] Streamlit app
- [ ] Deployment (Streamlit Community Cloud)

## Libraries

NumPy, pandas, scikit-learn, Matplotlib, joblib, TensorFlow / Keras, Streamlit.

## Use of AI tools

<!-- Edit this section so it is accurate before submitting. -->
Parts of the code in this repository were written with the help of an AI assistant (Claude, Anthropic).
All code was reviewed, run and understood by the author(s). No AI tool was used to write the project report.
