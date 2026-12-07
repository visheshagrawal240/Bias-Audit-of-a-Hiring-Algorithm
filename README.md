# Bias Audit of a Hiring Algorithm

## Project Overview

This project focuses on identifying, evaluating, and mitigating bias in machine learning-based hiring algorithms. It uses a Logistic Regression model to analyze gender-based discrimination and evaluate fairness using different statistical metrics.

The Adult Census Income Dataset is used as a proxy for hiring decisions, where predicting an income above $50K represents a favorable outcome, similar to a candidate being shortlisted for a job.

The project implements bias mitigation techniques using IBM's AI Fairness 360 (AIF360) toolkit and uses SHAP for model explainability.

## Objectives

- Identify gender-based bias in the dataset.
- Build a classification model using Logistic Regression.
- Evaluate model accuracy and fairness.
- Measure bias using Demographic Parity Difference and Equalized Odds Difference.
- Implement pre-processing and post-processing bias mitigation techniques.
- Compare model performance before and after bias mitigation.
- Explain individual model predictions using SHAP.
- Promote responsible, fair, and transparent AI development.

## Technologies and Libraries Used

- **Python** – Programming language
- **Jupyter Notebook** – Development environment
- **NumPy** – Numerical computations
- **Pandas** – Data manipulation and preprocessing
- **Matplotlib** – Data visualization
- **Scikit-learn** – Machine learning and model evaluation
- **AIF360** – Fairness evaluation and bias mitigation
- **SHAP** – Explainable Artificial Intelligence (XAI)

## Dataset Description

The project uses the Adult Census Income Dataset, which contains demographic, educational, and employment-related information about individuals.

| Attribute | Description |
|---|---|
| Original dataset size | 48,842 records |
| Original columns | 15 |
| Sample size | 20,000 records |
| Training dataset | 14,000 records |
| Testing dataset | 6,000 records |
| Features after encoding | 46 |
| Protected attribute | Sex |
| Target variable | Income |
| Privileged group | Male |
| Unprivileged group | Female |
| Favorable outcome | Income > $50K |
| Unfavorable outcome | Income ≤ $50K |

Dataset Source: https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv

## Project Workflow

### 1. Data Collection and Exploration

- Load the Adult Census Income Dataset.
- Understand the structure and characteristics of the dataset.
- Identify missing values and relevant features.
- Analyze gender-based disparities in income distribution.

### 2. Data Preprocessing

- Handle missing values using mode imputation.
- Remove unnecessary columns.
- Convert categorical variables into numerical values using one-hot encoding.
- Select 20,000 records for analysis.
- Split the dataset into 70% training data and 30% testing data.
- Perform numerical feature scaling.

### 3. Model Training

A Logistic Regression classification model is trained to predict whether an individual's income exceeds $50K.

The original model serves as the baseline for evaluating accuracy and fairness before applying bias mitigation techniques.

### 4. Bias Detection and Fairness Evaluation

The following fairness metrics are used to evaluate gender-based bias:

**Demographic Parity Difference (DPD)**

Measures the absolute difference in favorable prediction rates between privileged and unprivileged groups.

A value closer to zero indicates a smaller disparity in favorable predictions.

**Equalized Odds Difference (EOD)**

Measures the maximum absolute difference in true positive rates and false positive rates between privileged and unprivileged groups.

A value closer to zero indicates a smaller disparity in classification error rates.

### 5. Bias Mitigation

Two bias mitigation techniques are implemented using the AIF360 toolkit.

#### Reweighing – Pre-processing Technique

Reweighing assigns different weights to training samples based on their protected attribute and target class.

These weights are used during model training to reduce the influence of existing bias in the dataset.

#### Equalized Odds – Post-processing Technique

Equalized Odds Post-processing adjusts the predictions of the trained model to reduce differences in true positive rates and false positive rates across protected groups.

This technique improves fairness without retraining the original classification model.

### 6. Model Comparison

The original and bias-mitigated models are compared based on accuracy, Demographic Parity Difference, and Equalized Odds Difference.

Bar charts are used to visualize the trade-off between model accuracy and fairness.

### 7. Model Explainability Using SHAP

SHAP (SHapley Additive exPlanations) is used to understand how individual features influence model predictions.

A SHAP waterfall plot is generated to explain an individual prediction and identify features that contribute positively or negatively to the model's output.

This improves model transparency and helps identify the influence of protected attributes on predictions.

## Results and Performance Comparison

| Model | Accuracy | DPD | EOD |
|---|---:|---:|---:|
| Original Logistic Regression | 85.5% | 0.183 | 0.108 |
| Reweighing | 84.5% | 0.083 | 0.156 |
| Equalized Odds Post-processing | 82.8% | 0.092 | 0.036 |

## Key Findings

- The original Logistic Regression model achieved the highest accuracy of 85.5%, but exhibited gender-based disparities.
- The favorable outcome rate in the sampled dataset was 30.61% for males and 11.16% for females.
- Reweighing reduced Demographic Parity Difference by approximately 54.6%.
- Reweighing improved demographic parity but increased Equalized Odds Difference.
- Equalized Odds Post-processing reduced Equalized Odds Difference by approximately 66.7%.
- Bias mitigation introduced a trade-off between accuracy and fairness.
- Improving one fairness metric does not necessarily improve all fairness metrics.
- SHAP provided insights into the contribution of individual features to model predictions.

## Installation and Execution

### Step 1: Install Required Libraries

Run the following command in the terminal:

    pip install numpy pandas matplotlib scikit-learn aif360 shap notebook

### Step 2: Launch Jupyter Notebook

    jupyter notebook

### Step 3: Run the Notebook

- Open `Bias_Audit_Hiring_Algorithm(1).ipynb`.
- Execute all cells sequentially.
- Observe the model performance, fairness metrics, visualizations, and SHAP explanations.

An active internet connection is required to load the dataset from its public URL.

## Project Structure

    Bias-Audit-Hiring-Algorithm/
    ├── Bias_Audit_Hiring_Algorithm(1).ipynb
    └── README.md

## Applications

- AI fairness and bias auditing
- Responsible AI development
- Recruitment algorithm evaluation
- Ethical machine learning
- Algorithmic decision-making
- Explainable Artificial Intelligence

## Limitations

- The dataset contains income information rather than actual hiring decisions.
- The fairness analysis focuses only on gender as represented by the binary sex attribute in the dataset.
- The original model directly uses the protected attribute as a feature.
- Preprocessing steps such as imputation and categorical encoding could be improved by fitting them exclusively on training data.
- Bias mitigation may reduce overall model accuracy.
- No single fairness metric can guarantee complete algorithmic fairness.
- Further evaluation is required before applying such models to real-world recruitment systems.

## Future Scope

- Use real-world recruitment datasets.
- Extend fairness analysis to multiple protected attributes.
- Implement additional bias mitigation algorithms.
- Compare different machine learning classification models.
- Develop an interactive fairness monitoring dashboard.
- Explore additional explainable AI techniques.
- Investigate intersectional bias across demographic groups.

## Conclusion

This project demonstrates the importance of fairness, transparency, and accountability in machine learning systems. Although traditional machine learning models may achieve high accuracy, they can also reproduce existing societal biases.

By implementing Reweighing and Equalized Odds Post-processing, the project demonstrates how specific algorithmic disparities can be reduced. SHAP further improves transparency by explaining the contribution of individual features to model predictions.

The project highlights the importance of balancing predictive accuracy with fairness and developing responsible AI systems that support equitable decision-making.
