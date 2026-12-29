# Paisabazaar Credit Score Classification

## Project Overview

This project focuses on developing a machine learning system to classify customers into three credit score categories: **Good, Standard, and Poor**.

The project follows an end-to-end machine learning workflow, including data exploration, data preprocessing, exploratory data analysis, hypothesis testing, feature engineering, model development, hyperparameter tuning, and evaluation.

The dataset used in this project is synthetic.

## Objectives

- Explore and understand customer financial data.
- Perform data cleaning and preprocessing.
- Identify patterns and relationships through exploratory data analysis.
- Conduct statistical hypothesis testing.
- Engineer meaningful financial features.
- Train and compare multiple classification algorithms.
- Select and save the best-performing model.

## Dataset Description

- Dataset file: `dataset-2.csv`
- Dataset type: Synthetic dataset
- Number of records: 100,000
- Original features: 28
- Target variable: `Credit_Score`

The target variable contains three categories:

- Good
- Standard
- Poor

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib
- Git and GitHub

## Machine Learning Algorithms

The following classification algorithms were implemented:

1. Logistic Regression
2. Random Forest Classifier
3. Extra Trees Classifier

Hyperparameter tuning was performed to evaluate improvements in model performance.

## Model Performance

The tuned Random Forest Classifier was selected as the final model.

| Evaluation Metric |  Score |
| ----------------- | -----: |
| Accuracy          | 66.95% |
| Macro Precision   | 0.6555 |
| Macro Recall      | 0.7112 |
| Macro F1-score    | 0.6632 |

The evaluation was performed using a separate test dataset containing 20,000 records.

## Important Features

Permutation importance identified the following influential features:

1. Credit_Mix
2. Payment_of_Min_Amount
3. Interest_Rate
4. Outstanding_Debt
5. Debt_to_Income_Ratio

## Project Structure

```text
PAISABAAZAR_CREDIT_SCORE_PREDICTION/
│
├── dataset/
│   └── dataset-2.csv
│
├── paisabazaar_best_model.joblib
├── Sample_ML_Submission_Template.ipynb
├── README.md
└── .gitignore
```

## How to Run the Project

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Create and activate a Python virtual environment.
4. Install the required Python libraries.
5. Open `Sample_ML_Submission_Template.ipynb`.
6. Select the appropriate Python kernel.
7. Execute the notebook cells in order.

The saved model is available as `paisabazaar_best_model.joblib`.

## Limitations

- Model performance is not equally strong across all three credit score categories.
- The TF-IDF loan-description analysis was demonstrated separately and was not integrated into the final model.
- The log transformation demonstration was not applied to the final modeling features.
- The dataset is synthetic, so results may not represent real-world customer behaviour.
- Further validation using independent real-world data is necessary.

## Future Enhancements

- Improve classification performance through further feature engineering and optimization.
- Explore additional ensemble and boosting algorithms.
- Develop a user-friendly web application.
- Evaluate model fairness, reliability, and generalization.

## Disclaimer

This project is developed for academic and educational purposes. It is not intended for actual financial decision-making or credit approval.

The dataset is synthetic and the model requires further validation before any practical application.

## Author

**Dhanush J04**

GitHub: https://github.com/DhanushJ04

## Repository

https://github.com/DhanushJ04/paisabazaar-credit-score-classification

## Running the Streamlit Application

### 1. Clone the repository

git clone https://github.com/DhanushJ04/paisabazaar-credit-score-classification.git

### 2. Navigate to the project folder

cd paisabazaar-credit-score-classification

### 3. Install dependencies

python -m pip install -r requirements.txt

### 4. Run the application

python -m streamlit run app.py

### 5. Open the application

Open http://localhost:8501 in your browser.

## Application Features

- Customer financial information input form
- Automated feature engineering
- Machine learning-based credit score prediction
- Three prediction categories: Good, Standard and Poor
