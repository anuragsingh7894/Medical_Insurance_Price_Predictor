Medical Insurance Charges Predictor

I built this project to estimate an individual's medical insurance charges from a small set of demographic and lifestyle details. It combines a regression-modeling notebook with a Streamlit app: I explored and compared models in the notebook, saved a fitted model pipeline, and use that pipeline in the app to return a dollar estimate.

This is an educational prediction project. Its output is an estimate from the supplied training data, not a quote or a substitute for an insurer's pricing.

## Website interface

<img width="1620" height="836" alt="Screenshot 2026-12-25 220606" src="https://github.com/user-attachments/assets/ea696b80-f89d-455d-b757-5405b5c614df" />

## What the app does

The Streamlit page asks the user for:

- Age
- Sex
- BMI
- Number of children
- Smoking status
- US region

After **Predict Insurance Charges** is selected, the app sends those values to the saved model pipeline and displays the predicted charge in dollars. It also shows the current input values in a table. The form's input ranges and choices are defined in `app.py` (for example, age is limited to 18–100, and region has four choices).

## How I built it

### 1. Load and inspect the data

The notebook loads a dataset with `age`, `sex`, `bmi`, `children`, `smoker`, `region`, and the target `charges`. It checks the shape, data types, summary statistics, distinct values, missing values, and duplicate rows. The notebook's loading cell reads a Google Sheets CSV export URL. A local CSV with the same columns is also included in the project, but the notebook does not currently read that local file.

### 2. Prepare and explore the data

The notebook removes duplicate rows. In the recorded run, the data went from 1,338 rows to 1,337 after dropping one duplicate; it had no missing values. The notebook includes missing-value handling (median for numeric columns and mode for categorical columns) in case missing values occur.

For exploration, I plotted feature distributions and boxplots and reviewed correlations with charges. In the recorded data, smoking status had the strongest correlation with charges (about 0.79); charges were right-skewed, with high-cost outliers. The notebook caps IQR outliers in the numeric predictors `age`, `bmi`, and `children`, while retaining charge outliers because charges is the target. No skew transformation is applied.

### 3. Preprocess features

The target is `charges`; the predictors are the other six columns. A scikit-learn `ColumnTransformer` applies `StandardScaler` to `age`, `bmi`, and `children`, and one-hot encoding to `sex`, `smoker`, and `region` (with unknown categories ignored). The fitted preprocessing is kept with the estimator in a pipeline so the app can pass raw input columns directly to `predict()`.

### 4. Train and compare regressors

I used one 80/20 train/test split with `random_state=42`, then fitted these eight regressors in preprocessing pipelines: Linear Regression, Decision Tree, Random Forest, SVR, KNN, Gradient Boosting, AdaBoost, and Extra Trees.

The notebook evaluates MAE, MSE, RMSE, R², and adjusted R² on both the training and test sets. It flags overfitting when the train-minus-test R² gap exceeds 0.10. For example, in the saved notebook results, the untuned Gradient Boosting model had a test RMSE of about **$4,202** and test R² of **0.904**.

### 5. Tune and save a model

I used 5-fold `GridSearchCV` with negative RMSE scoring to tune Gradient Boosting and Random Forest. The notebook selected the tuned Gradient Boosting pipeline by its cross-validation RMSE. Its recorded parameters were 100 estimators, learning rate 0.05, max depth 3, and minimum samples per leaf 5. On the held-out test set, this tuned model had RMSE about **$4,238** and R² **0.902**. In this recorded run, tuning did not improve test RMSE over the untuned Gradient Boosting baseline; model selection was based on cross-validation RMSE.

The notebook saves the full fitted preprocessing-and-regression pipeline as `best_tuned_model.pkl`. The app loads that file and predicts from the six original input columns.

## Project files

| File | Purpose |
| --- | --- |
| `Medical_insurance.ipynb` | Data inspection, EDA, preprocessing, baseline model comparison, tuning, evaluation, and model saving. |
| `app.py` | Streamlit interface for collecting inputs and displaying a prediction. |
| `best_tuned_model.pkl` | Serialized fitted model pipeline loaded by the app. Keep it beside `app.py`. |
| `Medical_insurance_cost_prediction.xlsm.csv` | Local copy of the insurance data; the current notebook's data-loading cell instead reads a Google Sheets CSV URL. |
| `scaler.pkl` | Separate scaler artifact included with the files. `app.py` does not load it; the app uses the preprocessing contained in `best_tuned_model.pkl`. |
| `requirements.txt` | Python packages listed for the notebook and app. |

## Install and run

From the project folder, install the listed dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects `best_tuned_model.pkl` in the same folder as `app.py`. The dependency file lists `ipykernel`, `pandas`, `numpy`, `matplotlib`, `scikit-learn==1.9.1`, `streamlit`, `seaborn`, and `pillow`.

To reproduce the notebook's current data-loading path, the runtime needs access to its Google Sheets CSV URL. The local CSV is present, but using it instead requires changing the notebook's loading cell to read that file. The notebook's model-saving cell writes `best_tuned_model.pkl` to its current working directory; place the resulting file alongside `app.py` for the app to load it.

## Notes and limitations

- The model learns from the dataset and inputs described above. Its predictions can be inaccurate for people or situations that differ from that data.
- The notebook uses a single train/test split and reports metrics for that split; the recorded scores are not a guarantee of future performance.
- The app constrains input values in its widgets, while the notebook's interactive prompt does not apply those same bounds.
- `app.py` references an externally hosted animated illustration and imports Google Fonts in its page styling. Those visual assets depend on external availability; they are not included as local project files.
