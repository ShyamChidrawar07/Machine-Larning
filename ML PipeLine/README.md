# Machine Learning Pipeline using Scikit-learn

This notebook demonstrates how to build an end-to-end machine learning pipeline using Python and Scikit-learn. The main objective is to understand how data preprocessing and model training can be combined into a single workflow.

The Bank Marketing dataset is used to demonstrate binary classification with Logistic Regression.

## Dataset

- **Dataset:** [Bank Marketing – ML Ready Dataset](https://www.kaggle.com/datasets/arshmankhalid/bank-marketing-ml-ready-dataset)
- **Records:** 45,211
- **Input features:** 16
- **Target:** `TARGET` (Yes/No)
- **Train-test split:** 80:20, stratified

The dataset is downloaded directly using KaggleHub.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- KaggleHub
- Jupyter Notebook / Google Colab

## Preprocessing Techniques

| Feature type | Missing value imputation | Encoding | Scaling |
| --- | --- | --- | --- |
| Numerical | Median | — | StandardScaler |
| Nominal categorical | Most frequent | OneHotEncoder | — |
| Ordinal categorical | Most frequent | OrdinalEncoder | StandardScaler |
| Target variable | — | LabelEncoder | — |

The separate preprocessing pipelines are combined using `ColumnTransformer`. A cloned transformer is used to inspect the transformed training data without modifying the original transformer.

## Pipeline Architecture

```mermaid
flowchart TD
    A[Training Data] --> B[ColumnTransformer]
    B --> C[Numerical Pipeline]
    B --> D[Nominal Pipeline]
    B --> E[Ordinal Pipeline]
    C --> F[Combined Features]
    D --> F
    E --> F
    F --> G[Logistic Regression]
    G --> H[Predictions]
```

## Implementation Workflow

1. Import and inspect the dataset.
2. Separate independent and dependent variables.
3. Identify numerical, nominal and ordinal features.
4. Encode the target variable.
5. Split the dataset into training and testing sets.
6. Create separate preprocessing pipelines.
7. Combine preprocessing pipelines using ColumnTransformer.
8. Initialize the Logistic Regression model.
9. Create the final machine learning pipeline.
10. Train the pipeline using the training data.
11. Generate predictions on the testing data.
12. Evaluate model performance.

## Model Performance

The following results are taken from the saved notebook execution.

**Accuracy: 90.16%**

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| No (0) | 0.92 | 0.97 | 0.95 | 7,985 |
| Yes (1) | 0.65 | 0.35 | 0.45 | 1,058 |
| Macro average | 0.78 | 0.66 | 0.70 | 9,043 |
| Weighted average | 0.89 | 0.90 | 0.89 | 9,043 |

### Confusion Matrix

| | Predicted No | Predicted Yes |
| --- | ---: | ---: |
| Actual No | 7,783 | 202 |
| Actual Yes | 688 | 370 |

Although the model achieves 90.16% accuracy, recall for the positive class is relatively low. This highlights why accuracy alone is not sufficient when evaluating an imbalanced dataset.

## How to Run

1. Download or open [ml_pipeline.ipynb](ml_pipeline.ipynb) in Jupyter Notebook or Google Colab.
2. Install the required libraries if they are not already available:

   ```bash
   pip install pandas scikit-learn kagglehub
   ```

   Use Scikit-learn 1.2 or newer for the preprocessing options used in the notebook.
3. Run all cells sequentially. KaggleHub downloads the dataset automatically; Kaggle authentication may be required depending on the environment.

## Key Learnings

- Creating reusable preprocessing pipelines for different feature types.
- Combining column-wise transformations using ColumnTransformer.
- Integrating preprocessing and model training into a single Pipeline.
- Preventing preprocessing-related data leakage by fitting on training data only.
- Maintaining consistent transformations for training, testing and unseen data.
- Evaluating binary classification using accuracy, confusion matrix and classification report.

## Scope and Limitations

This notebook is intended for learning machine learning pipelines, not for model optimization or production deployment. It retains the call duration feature (`Duration`), which would not be available for predictions made before a marketing call. Hyperparameter tuning, cross-validation and class imbalance handling are outside the scope of this implementation.
