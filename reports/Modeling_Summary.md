
# Used-Car Price Prediction — Modeling Experiment Log

## 1. Initial Modeling Strategy

The modeling phase started using a 20,000-record sample dataset while the actual project dataset was still being prepared.

The initial objective was to explore different regression algorithms, compare their performance, identify promising model families, and eventually select the strongest candidate.

Rather than relying on a single algorithm, I decided to experiment with several approaches, particularly tree-based models, and investigate whether combining different models could improve prediction accuracy.

All initial experiments used the same training/validation split (80/20) and random state (42) to maintain consistency in comparisons.

## 2. Initial Model Experiments

I tested several regression algorithms individually.

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Decision Tree | 0.2443 | 6,633.00 | 9,752.52 |
| Random Forest | 0.5986 | 4,875.17 | 7,107.63 |
| Gradient Boosting | 0.6194 | 4,757.81 | 6,921.19 |
| XGBoost | 0.6175 | 4,733.37 | 6,938.04 |
| LightGBM | 0.6191 | 4,713.05 | 6,923.96 |
| HistGradientBoosting | 0.6194 | 4,708.81 | 6,921.19 |
| CatBoost (One-Hot Encoded) | 0.6261 | 4,682.55 | 6,859.78 |

### Observations

- Decision Tree performed considerably worse than the other tree-based approaches.
- Random Forest improved performance by combining multiple decision trees.
- Gradient Boosting, XGBoost, LightGBM, and HistGradientBoosting achieved relatively similar results.
- CatBoost achieved the strongest individual result among these initial experiments.

This led me to investigate whether combining the strongest models could produce an even better result.

## 3. Model Combination Experiments

Instead of simply selecting the best individual algorithm, I explored different ways of combining predictions.

### 3.1 Top 3 Ensemble — Prediction Averaging

**Selected models:**
- CatBoost
- Gradient Boosting
- Random Forest

The first approach combined their predictions through averaging.

The idea was that different models might capture different patterns, allowing their combined predictions to compensate for individual weaknesses.

Results:

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| CatBoost | 0.6261 | 4,682.55 | 6,859.78 |
| Gradient Boosting | 0.6194 | 4,757.81 | 6,921.19 |
| Random Forest | 0.5986 | 4,875.17 | 7,107.63 |
| Top 3 Ensemble | 0.6221 | 4,719.80 | 6,896.89 |

**Conclusion:** Simple averaging did not improve performance. The combined prediction was weaker than individual CatBoost.

### 3.2 Stacking Regressor

After the averaging experiment, I considered whether a more intelligent combination could perform better.

Instead of giving every model equal influence, I used a Stacking Regressor.

The base models were:
- CatBoost
- Gradient Boosting
- Random Forest

A Linear Regression model was used as the meta-model to learn how to combine their predictions.

Results:

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| CatBoost | 0.6261 | 4,682.55 | 6,859.78 |
| Gradient Boosting | 0.6194 | 4,757.81 | 6,921.19 |
| Random Forest | 0.5986 | 4,875.17 | 7,107.63 |
| Stacking Regressor | 0.6281 | 4,676.03 | 6,841.67 |

Training took approximately 7 minutes and 39 seconds.

**Conclusion:** Stacking produced a slight improvement over individual CatBoost, but the improvement was too small relative to the additional computational time.

### 3.3 Linear Regression + CatBoost Residual Learning

I then explored another idea: combining a linear model with a nonlinear model.

The hypothesis was that Linear Regression could learn the general linear relationships, while CatBoost could learn and correct the remaining prediction errors.

The implementation worked as follows:

1. Linear Regression generated initial predictions.
2. Out-of-fold predictions were generated to calculate training residuals.
3. CatBoost was trained to predict those residuals.
4. The final prediction combined the linear prediction with CatBoost's correction.

Results:

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.5784 | 5,183.56 | 7,284.61 |
| Native CatBoost | 0.6334 | 4,636.28 | 6,792.35 |
| Linear + CatBoost Residual | 0.6291 | 4,739.59 | 6,832.64 |

The combined approach took approximately 12.34 seconds.

**Conclusion:** The experiment did not outperform Native CatBoost. The additional linear learning stage did not provide a useful improvement.

## 4. Switching to Native CatBoost

One of the most important decisions during the modeling experiments was investigating CatBoost's native categorical feature handling.

Until this point, the CatBoost experiment used One-Hot Encoding, producing 228 processed features.

I questioned whether One-Hot Encoding was necessary when CatBoost was specifically designed to handle categorical features.

I therefore implemented another version using CatBoost's native categorical processing.

### Results

| Configuration | R² | MAE | RMSE | Training Time |
|---|---:|---:|---:|---:|
| CatBoost + One-Hot Encoding | 0.6261 | 4,682.55 | 6,859.78 | — |
| Native CatBoost | **0.6334** | **4,636.28** | **6,792.35** | 4.25 sec |

Native CatBoost achieved better results while reducing the need for manual categorical encoding.

This became the strongest individual model in the sample-data experiments.

## 5. Transition to the Actual Project Dataset

Once the team completed the cleaned dataset, I moved from sample-data experiments to the actual project data.

An initial dataset file was mistakenly selected.

This dataset contained extremely unusual target values, including prices reaching billions, which resulted in:

| Metric | Result |
|---|---:|
| R² | -0.0844 |
| MAE | 147,982.91 |
| RMSE | 8,101,525.08 |

The investigation showed that the dataset contained zero prices and extreme price values.

Rather than attempting to optimize the model against these results, I stopped the experiment and obtained the correct cleaned dataset.

### Target Leakage Investigation

The correct cleaned dataset contained an additional column named `log_price`.

I discovered that this column was derived mathematically from the target `price`.

The first CatBoost experiment accidentally included this column among the input features, producing an artificially high R² of 96.88%.

I identified this as target leakage and excluded `log_price` from the model inputs.

The experiment was repeated with `price` retained exclusively as the target.

## 6. Current Best Model — Native CatBoost on Actual Data

After correcting the dataset selection and target leakage, I trained Native CatBoost on the actual cleaned dataset.

### Dataset Configuration

| Item | Value |
|---|---:|
| Dataset | train_clean.csv.gz |
| Total records | 262,112 |
| Training records | 209,689 |
| Validation records | 52,423 |
| Split | 80/20 |
| Categorical features | 12 |

The experiment retained CatBoost's native categorical handling without One-Hot Encoding or numerical scaling.

The initial model configuration was kept simple to establish a reliable baseline before optimization.

### Corrected Results

| Metric | Result |
|---|---:|
| R² | **0.723134 (72.31%)** |
| MAE | 4,283.70 |
| RMSE | 8,060.78 |
| Training Time | 11.78 seconds |
| Prediction Time | 0.25 seconds |

This is currently the strongest confirmed result on the actual project dataset.

## 7. Overall Conclusions

The experiments produced several important findings:

1. Testing different tree-based algorithms helped identify CatBoost as a strong individual candidate.
2. Simple prediction averaging did not improve the strongest individual model.
3. Stacking produced a small improvement on the sample dataset, but required considerably more training time.
4. Combining Linear Regression with CatBoost residual learning did not produce a better result.
5. Native CatBoost outperformed its One-Hot Encoded version in the initial sample-data experiments.
6. Switching to the correct cleaned dataset and removing target leakage was essential to obtaining a meaningful evaluation.
7. Native CatBoost currently provides the strongest confirmed baseline on the actual project dataset.

## 8. Next Experiments

The next stage will focus on improving the current Native CatBoost model rather than immediately introducing more complicated combinations.

Planned experiments:

- Hyperparameter optimization.
- Different tree depths and iteration counts.
- Learning-rate experiments.
- Regularization and early stopping.
- Cross-validation to evaluate performance stability.
- Comparison against other promising algorithms using the actual project dataset and identical validation conditions.

**Current Champion: Native CatBoost Regressor — 72.31% R² on the actual cleaned dataset.**

This remains a baseline validation result. Final model selection will depend on further experiments and evaluation on unseen data.
