# Titanic Survival Prediction with Logistic Regression

A personal machine learning project that uses binary Logistic Regression to estimate whether a Titanic passenger survived. The notebook covers the theory, exploratory analysis, preprocessing, model training and evaluation.

## Project Files

| File | Purpose |
| --- | --- |
| `logistic_regression_model(1).ipynb` | Theory and practical implementation |
| `README.md` | Project overview and setup instructions |
| `train.csv` | Labelled Titanic passenger data, supplied separately |

## Dataset

The notebook reads the labelled Titanic data from `/content/titanic/train.csv` in Google Colab.

The target column is `Survived`.

- `0` means the passenger did not survive.
- `1` means the passenger survived.

The model uses passenger class, sex, age, fare, family counts and embarkation location. It also creates `FamilySize` and `IsAlone` from the family counts.

## Workflow

1. Load the labelled data and inspect its structure, missing values and target distribution.
2. Split the data into training and validation portions using stratification.
3. Explore survival patterns with distribution plots, grouped bar charts, a box plot and a correlation heatmap.
4. Engineer family features and separate inputs from targets.
5. Impute missing values, scale numerical features and one-hot encode categorical features within a pipeline.
6. Train Logistic Regression and compare regularization values using five-fold cross-validation.
7. Predict validation classes and probabilities, and visualize the sigmoid using model scores.
8. Evaluate accuracy, precision, recall, F1-score, ROC-AUC and log loss. Review the confusion matrix, ROC curve and coefficients.

## Run in Google Colab

1. Open `logistic_regression_model(1).ipynb` in Google Colab.
2. Upload `train.csv` to `/content/titanic/` using the Files panel. Create the folder if needed.
3. Skip the notebook's Kaggle download cell if the CSV is already present. That cell uses a Colab secret named `KAGGLE_API_TOKEN` and runs a forced download. Only run it if you intend to download the data and have configured access.
4. Run the remaining cells in order, starting with the imports. The feature engineering cell must run before model training.

To use a local Jupyter environment, install the dependencies below and change the CSV path to the location of your file. The Colab-specific download cell can be skipped.

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

## Key Concepts

- **Sigmoid** converts the model's linear score into a survival probability.
- **Log-odds** represent the linear score for binary Logistic Regression.
- **Regularization** controls coefficient size. Smaller `C` means stronger regularization.
- **Log loss** evaluates predicted probabilities. Lower values are better.
- **ROC-AUC** measures how well the model ranks survivors above non-survivors.

## Evaluation and Limitations

The notebook evaluates the model on held-out labelled passengers. Cross-validation selects `C` using the training portion only. Review the notebook's actual scores and charts after running it.

The model assumes a linear relationship between the selected feature terms and log-odds. The small historical dataset and potentially related passengers limit how broadly the results can be generalized. Coefficients describe associations and do not establish causation.
