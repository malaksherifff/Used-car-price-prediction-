# 🚗 Used Car Price Prediction

**ECE3403 team project · Kaggle competition · Regression**

Two used cars of the same brand can differ in price by thousands of dollars because of age, mileage, condition, model and more. Our task is to **predict the listed price of a used car** from the information in its advertisement.

This is a supervised regression problem on real, messy listings: many fields are blank, the same car is often posted more than once, and some prices are clearly fake (0, 123456789, or billions).

## Contents

- [Goal](#goal)
- [Dataset](#dataset)
- [Project pipeline](#project-pipeline)
- [Team and responsibilities](#team-and-responsibilities)
- [1. Exploratory data analysis](#1-exploratory-data-analysis-shrouq)
- [2. Cleaning and feature engineering](#2-cleaning-preprocessing-and-feature-engineering-malak)
- [3. Model selection](#3-model-selection-ahmed)
- [4. Hyperparameter tuning](#4-hyperparameter-tuning-bahaa-and-shrouq)
- [Repository structure and how to run](#repository-structure)

## Goal

1. Understand the data before changing it.
2. Clean it without leaking the answer into the features.
3. Compare several regression models fairly.
4. Tune the best one and predict the price of every car in the test set.

| Metric | Meaning | Better |
|---|---|---|
| **MAE** | Average size of the error, in dollars | Lower |
| **RMSE** | Like MAE, but punishes big mistakes more | Lower |
| **R²** | Share of the price variation the model explains | Higher |

## Dataset

| File | Rows | Columns | Notes |
|---|---:|---:|---|
| `train.csv` | 290,129 | 20 | Includes `price`, the target |
| `test.csv` | 124,341 | 19 | No price |
| `Sample_Submition.csv` | 124,341 | 2 | Submission format (`id`, `Target`) |

The features describe the car (`year`, `manufacturer`, `model`, `condition`, `cylinders`, `fuel`, `odometer`, `title_status`, `transmission`, `drive`, `size`, `type`, `paint_color`) and the listing (`state`, `lat`, `long`, `posting_date`). All ads were posted between April and May 2021.

## Project pipeline

```mermaid
flowchart LR
    A[Raw data<br/>290,129 rows] --> B[EDA<br/>Shrouq]
    B --> C[Cleaning and<br/>feature engineering<br/>Malak]
    C --> D[Model comparison<br/>Ahmed]
    D --> E[Tuning<br/>Bahaa and Shrouq]
    E --> F[Optuna + Native CatBoost<br/>final model]
```

## Team and responsibilities

| Member | Responsibility | What they did | Main files |
|---|---|---|---|
| **Shrouq El-Shafey** | EDA and model tuning | Explored the data, wrote the EDA report and cleaning recommendations; worked on Randomized Search and on keeping the comparison fair | `01_EDA.ipynb`, `Shrouq_EDA_Report.pdf`, `CatBoost_tuning_random.ipynb` |
| **Malak Sherif** | Cleaning, preprocessing, feature engineering | Removed reposts and invalid rows, filled missing values, handled outliers, created features, encoded, scaled, prepared the test set | `02_Preprocessing_and_Feature_Engineering.ipynb`, `02b_Prepare_Test_Data.ipynb` |
| **Ahmed Marzouk** | Modeling | Trained and compared regression models and ensembles; selected Native CatBoost | `models/`, `main.ipynb`, `Modeling_Summary.md` |
| **Mohamed Bahaa** | Model tuning | Set up Randomized Search and Optuna tuning; produced the Optuna submission | `CatBoost_tuning_*.ipynb`, `submission_optuna.csv` |

---

## 1. Exploratory data analysis (Shrouq)

The full write-up is in [`reports/Shrouq_EDA_Report.pdf`](reports/Shrouq_EDA_Report.pdf).

### Missing values

![Missing values by feature](reports/figures/eda_missing.png)

`size` (71.6%), `cylinders` (41.1%), `condition` (40.0%), `drive` (30.4%), `paint_color` (30.0%) and `type` (21.6%) have the most blanks. The rest are under 4%. Shrouq advised against dropping these columns right away, because the fact that a value is missing may itself be informative.

### Duplicates and suspicious prices

- There are no exact duplicate rows or repeated ids.
- A near-duplicate check (same manufacturer, model, year and state, odometer within 1,000 miles, posted within 7 days) flagged **57,163 potential pairs**. These are candidates to investigate, not proven duplicates.
- **21,144 rows have a price of 0.** They also miss more information than other listings (`condition` is blank in 68% of them, against 38%).
- The highest prices include 3,736,928,711, 1,234,567,890 and 123,456,789, which look like typos or placeholders.

### Price distribution

The mean price (about $56,015) is far above the median ($15,233) because of a few huge values. A log transformation gives a much more balanced shape:

![Log price distribution](reports/figures/eda_log_price.png)

### Year and mileage

![Year and odometer against log price](reports/figures/eda_year_odometer.png)

Newer cars generally cost more, and higher mileage generally means a lower price.

### Correlation

![Correlation heatmaps](reports/figures/eda_correlation.png)

| Feature | Pearson (log price) | Spearman (price) |
|---|---:|---:|
| `year` | 0.28 | 0.63 |
| `odometer` | -0.15 | -0.56 |
| `lat`, `long` | very weak | very weak |

### Categorical features

![Median price of the top 15 manufacturers](reports/figures/eda_manufacturer.png)

Medians were compared because they are less affected by fake prices.

| Feature | Highlight (median price) |
|---|---|
| Manufacturer | RAM is highest ($29,999) and Honda lowest ($8,995) among the 15 most listed |
| Fuel | Diesel $31,998, electric $24,990, gas $13,500, hybrid $12,500 |
| Drive | 4WD $19,995 and RWD $18,990, well above FWD $9,999 |
| Type | Pickups $27,995 and trucks $25,000, against sedans $10,995 |
| Title status | Rebuilt and salvage sell below clean titles |
| Condition | Not perfectly ordered: "good" is above "excellent" and even "new" |

The distributions overlap heavily, so no single feature explains the price.

---

## 2. Cleaning, preprocessing and feature engineering (Malak)

### From recommendation to action

| EDA recommendation | What was done |
|---|---|
| Check repeated listings before deleting | Removed ads identical in everything except date and location |
| Remove zero and fake prices | Kept prices from $500 up to under $500,000 |
| Do not drop high-missing columns | Added missing flags and an `unknown` category |
| Try a log of price | Added `log_price` |
| Try car age | Added `car_age` |
| Learn values from training data only | Test set is filled, encoded and scaled with training statistics |

### Cleaning steps

1. Dropped `id` and `Unnamed: 0`.
2. Removed **108,551 reposts** (37.4% of rows).
3. Removed prices of 0, of $500,000 or more, and below $500.
4. Treated `title_status = "missing"` as a blank.
5. Filled `year` and `odometer` with the median, and `lat`/`long` with the state median.
6. Filled `fuel`, `transmission` and `title_status` with the most common value, and `manufacturer` with `unknown`.
7. Added missing flags for `size`, `cylinders`, `condition`, `drive`, `paint_color`, `type` and `model`, then filled them with `unknown`.
8. Capped `odometer` at 500,000 and removed cars older than 1950.
9. Replaced 58 locations outside the US with the state median.

| Stage | Training rows |
|---|---:|
| Original | 290,129 |
| After removing reposts | 181,578 |
| After removing zero prices | 169,202 |
| After removing prices of $500,000 or more | 169,175 |
| After removing cars older than 1950 | 168,573 |
| After removing prices below $500 (final) | **164,786** |

### Feature engineering

- `log_price`: reduced price skew from 3.19 to -0.44.
- `car_age`: posting year minus model year (negative values set to 0).
- `odometer_per_year`: mileage divided by age (age 0 counts as 1).
- One-hot encoding for the small categorical columns.
- `cylinders` converted from text to a number.
- Count and average price for `manufacturer`, `model` and `state`. Averages come from the 80% training part only, and groups with fewer than 10 cars use a fallback.
- MinMax scaling for skewed columns and Standard scaling for the others.

### Test set

No test row is deleted, since every car needs a prediction. All 124,341 rows are kept, and all fill values, counts, averages and scalers come from the training data.

| Output | Contents | Meant for |
|---|---|---|
| `train_clean.csv.gz`, `test_clean.csv.gz` | Text categories kept | CatBoost |
| `train_scaled.csv.gz`, `test_scaled.csv.gz` | Numbers only, encoded and scaled | Linear-type models |

---

## 3. Model selection (Ahmed)

### First experiments

These used a **20,000-row synthetic sample** while the real data was still being cleaned (80/20 split, seed 42). They are useful for ranking models, not as final scores.

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Decision Tree | 0.2443 | 6,633 | 9,753 |
| Linear Regression | 0.5784 | 5,184 | 7,285 |
| Ridge | 0.5784 | 5,183 | 7,284 |
| LASSO | 0.5792 | 5,174 | 7,278 |
| Random Forest | 0.5986 | 4,875 | 7,108 |
| XGBoost | 0.6175 | 4,733 | 6,938 |
| LightGBM | 0.6191 | 4,713 | 6,924 |
| Gradient Boosting | 0.6194 | 4,758 | 6,921 |
| HistGradientBoosting | 0.6194 | 4,709 | 6,921 |
| CatBoost (one-hot) | 0.6261 | 4,683 | 6,860 |
| Averaging ensemble (CatBoost, GB, RF) | 0.6221 | 4,720 | 6,897 |
| Stacking (same three models) | 0.6281 | 4,676 | 6,842 |
| Linear + CatBoost on residuals | 0.6291 | 4,740 | 6,833 |
| **Native CatBoost** | **0.6334** | **4,636** | **6,792** |

### Why Native CatBoost

- It had the best R², MAE and RMSE of everything tried.
- It reads text categories directly, so `model` does not need thousands of one-hot columns.
- It was fast (about 4 seconds on the sample). Stacking took over 7 minutes and still scored lower.

On the first cleaned version of the real data (262,112 rows) it reached **R² 0.7231**. An early run scored 0.9688 because `log_price`, which is calculated from the target, was among the inputs. This **target leakage** was found and removed.

---

## 4. Hyperparameter tuning (Bahaa and Shrouq)

Both searches start from the same baseline (100 trees, depth 6, learning rate 0.1), use 30 trials with 3-fold cross-validation, and choose by MAE. The 20% validation set is not used during the search.

| Setting | Range |
|---|---|
| `iterations` | 300 to 1500 |
| `depth` | 4 to 10 |
| `learning_rate` | 0.01 to 0.2 |
| `l2_leaf_reg` | 1 to 30 |
| `random_strength` | 0.1 to 10 |
| `bagging_temperature` | 0.1 to 10 |

- **Randomized Search** picks combinations at random.
- **Optuna (TPE)** uses the results of earlier trials to choose the next ones.

### Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline Native CatBoost | 4,208.39 | 8,148.25 | 0.6891 |
| CatBoost + Randomized Search | 3,326.68 | 6,784.13 | 0.7845 |
| **CatBoost + Optuna** (selected) | **3,257.49** | **6,714.99** | **0.7888** |

| Improvement over baseline | MAE | RMSE | R² |
|---|---:|---:|---:|
| Randomized Search | 21.0% lower | 16.7% lower | +0.0954 |
| **Optuna** | **22.6% lower** | **17.6% lower** | **+0.0997** |

### Why Optuna + Native CatBoost

Both tuned models are clearly better than the baseline. Optuna is slightly ahead of Randomized Search on all three metrics, so it was chosen as the final model.

---

## Repository structure

```
├── data/          raw, cleaned and scaled datasets
├── notebooks/     EDA, preprocessing, modeling and tuning
├── models/        final baseline and tested model scripts
├── reports/       EDA report, modeling log and figures
└── outputs/       output files
```

## How to run

```bash
git clone https://github.com/malaksherifff/Used-car-price-prediction-.git
cd Used-car-price-prediction-
pip install pandas numpy matplotlib seaborn scikit-learn catboost xgboost lightgbm optuna jupyter
jupyter notebook
```

Run the notebooks in this order:

1. `01_EDA.ipynb`
2. `02_Preprocessing_and_Feature_Engineering.ipynb`
3. `02b_Prepare_Test_Data.ipynb`
4. `CatBoost_tuning_random.ipynb` and `CatBoost_tuning_optuna.ipynb` (these can take a long time)

The early experiments in `main.ipynb` need the synthetic sample file, which is not in the repository.
