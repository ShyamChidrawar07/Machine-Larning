# Student Performance Prediction using Linear Regression

This project compares Simple Linear Regression (SLR) and Multiple Linear Regression (MLR) to predict student performance. It covers regression fundamentals, exploratory data analysis, preprocessing, model training, cross-validation and performance evaluation using Scikit-learn.

## Dataset

[Student Performance — Kaggle](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)

- Records: 10,000
- Columns: 6
- Missing values: 0
- Identical records: 127 (retained in the notebook)
- Target variable: Performance Index

| Feature | Type |
|---|---|
| Hours Studied | Numerical |
| Previous Scores | Numerical |
| Extracurricular Activities | Categorical (Yes/No) |
| Sleep Hours | Numerical |
| Sample Question Papers Practiced | Numerical |
| Performance Index | Continuous target |

## Technologies Used

Python, Pandas, Matplotlib, Seaborn, Scikit-learn, KaggleHub and Google Colab.

## Project Workflow

1. Load the dataset using KaggleHub.
2. Perform data summary, quality checks and feature classification.
3. Analyze correlations and separate features from the target.
4. Split the dataset into 80% training and 20% testing data.
5. Configure 5-fold cross-validation on the training set.
6. Train and evaluate Simple Linear Regression using Previous Scores.
7. Build a preprocessing and regression pipeline for Multiple Linear Regression using all five features.
8. Compare model performance and analyze residuals.

## Models

### Simple Linear Regression

Previous Scores is selected as the independent variable because it has the strongest observed correlation (0.92) with Performance Index.

### Multiple Linear Regression

All five input features are used. The pipeline combines a ColumnTransformer, OneHotEncoder (`drop='first'`, `handle_unknown='ignore'`) and LinearRegression. Numerical features are passed through unchanged. Preprocessing is fitted within each cross-validation fold.

## Model Performance

### 5-Fold Cross-Validation (Mean Scores)

| Metric | SLR | MLR |
|---|---:|---:|
| MAE | 6.6239 | 1.6208 |
| MSE | 60.2213 | 4.1772 |
| RMSE | 7.7593 | 2.0432 |
| R² | 0.8363 | 0.9887 |

### Test Set Results

| Metric | SLR | MLR |
|---|---:|---:|
| MAE | 6.5575 | 1.6111 |
| MSE | 58.9491 | 4.0826 |
| RMSE | 7.6778 | 2.0206 |
| R² | 0.8409 | 0.9890 |

## Visualizations

- Correlation heatmap
- Simple Linear Regression best-fit line
- Actual vs predicted values for MLR
- Residual plots and residual distribution
- R² and error metric comparison
- Residual density comparison

## How to Run

1. Download [linear_regression_model.ipynb](linear_regression_model.ipynb) and open it in Google Colab or Jupyter Notebook.
2. Install the required libraries if necessary:

   ```bash
   pip install pandas matplotlib seaborn "scikit-learn>=1.4" kagglehub
   ```

3. Run all cells in order. The notebook downloads the dataset using KaggleHub.

## Conclusion

Multiple Linear Regression performed better across all reported evaluation metrics, achieving a test R² of 0.9890 and reducing RMSE by approximately 73.68% compared with Simple Linear Regression. The results demonstrate the benefit of including multiple relevant features when predicting student performance on this dataset.

## Limitations

The notebook selects the SLR feature using a correlation analysis of the full dataset before splitting. For a stricter evaluation, feature selection should be performed using training data only. Identical records are retained, so potential overlap between training and testing observations should also be considered when interpreting the results.
