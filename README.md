# Banking Customer Complaint Classification
### NLP | Text Classification | Naive Bayes | Logistic Regression

## 1. Project Overview

Banks receive thousands of customer complaints across different products and services. Manually reviewing and categorising these complaints can be time-consuming and difficult to scale.

This project uses **Natural Language Processing (NLP)** and machine learning to automatically classify banking customer complaints into predefined categories based on their written narratives.

The objective is to build a text classification pipeline that can help financial institutions organise customer complaints, identify recurring issues and support complaint-handling workflows.

## 2. Business Problem

A financial institution wants to automatically identify the nature of a customer's complaint from the complaint description.

For example:

- Account access problems should be classified as *Managing an account*.
- Unrecognised purchases should be classified as *Problem with a purchase shown on your statement*.
- Suspicious activity should be classified as *Fraud or scam*.

**Business objective:** Reduce manual complaint categorisation effort and support faster complaint routing and analysis.

## 3. Dataset

**Source:** [Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

The project uses historical complaint narrative exports from the CFPB.

| Dataset attribute | Details |
|---|---|
| Period selected | January 2022 – December 2025 |
| Final records | 150,308 |
| Input feature | Consumer complaint narrative |
| Target variable | Complaint issue |
| Number of classes | 5 |
| Missing narratives | 0 |
| Duplicate narratives | 0 |

### Complaint Categories

The project focuses on five banking-related complaint categories:

1. Managing an account
2. Other transaction problem
3. Problem with a purchase shown on your statement
4. Fraud or scam
5. Closing an account

The dataset was filtered to the selected complaint categories, and duplicate narratives and conflicting narrative labels were handled during preparation.

## 4. Project Workflow

The project follows a structured machine learning workflow:

1. Data understanding and exploratory data analysis.
2. Text preprocessing and cleaning.
3. Text feature extraction using Bag of Words and TF-IDF.
4. Model training using Multinomial Naive Bayes and Logistic Regression.
5. Model evaluation and comparison.
6. Best-model selection and prediction on new complaint narratives.

## 5. Text Preprocessing

The complaint narratives undergo the following preprocessing steps:

- Convert text to lowercase.
- Remove URLs.
- Remove punctuation and unnecessary special characters.
- Normalize whitespace.
- Handle common redaction placeholders.
- Preserve meaningful words and negations.

The cleaned complaint narratives are then transformed into numerical features for machine learning.

## 6. Text Vectorization

Two text representation techniques are explored:

**Bag of Words (BoW)**

Represents text using word occurrence frequencies.

**TF-IDF (Term Frequency–Inverse Document Frequency)**

Assigns importance to words based on their frequency within a document and their distribution across the document collection.

Both techniques use unigram and bigram features.

## 7. Machine Learning Models

The following models are trained and compared:

| Algorithm | Feature representation |
|---|---|
| Multinomial Naive Bayes | Bag of Words |
| Multinomial Naive Bayes | TF-IDF |
| Logistic Regression | Bag of Words |
| Logistic Regression | TF-IDF |

Multinomial Naive Bayes serves as the primary probabilistic classification approach, while Logistic Regression is used as a comparative benchmark.

## 8. Model Evaluation

Models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Confusion Matrix

### Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression + TF-IDF | 77.10% | **75.79%** |
| Logistic Regression + BoW | 74.63% | 72.36% |
| Naive Bayes + BoW | 69.96% | 69.86% |
| Naive Bayes + TF-IDF | 73.84% | 67.77% |

**Selected model: Logistic Regression + TF-IDF**

The model achieved the highest Macro F1-score among the four evaluated combinations.

Macro F1 is particularly useful here because it gives equal importance to each complaint category, including categories with fewer training examples.

## 9. Prediction Demo

The trained model can classify a new customer complaint and return the predicted category along with probabilities for all five categories.

Example:

**Input complaint:**

"My credit card statement contains a purchase that I never made."

**Predicted category:**

`Problem with a purchase shown on your statement`

**Predicted class probability:** 99.99%

The prediction probabilities are model estimates and should not be interpreted as guaranteed correctness.

## 10. Project Structure

```text
Banking_Customer_Complaint_Classification/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── trained/
│   └── vectorization/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_text_preprocessing.ipynb
│   ├── 03_text_vectorization.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_prediction_demo.ipynb
│
├── src/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 11. Installation and Execution

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2: Navigate to the project directory

```bash
cd Banking_Customer_Complaint_Classification
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the notebooks

Execute the notebooks in numerical order, beginning with data understanding and ending with the prediction demo.

Ensure the required dataset and generated model artifacts are available in their respective directories before running downstream notebooks.

## 12. Business Applications

This classification system can support:

- Automated complaint categorisation.
- Complaint routing to relevant departments.
- Identification of recurring customer issues.
- Customer service workload analysis.
- Complaint trend monitoring.
- Support for operational decision-making.

## 13. Limitations and Future Improvements

- Some complaint categories contain similar language, which can lead to misclassification.
- The dataset contains class imbalance.
- The current classification scope is limited to five predefined categories.
- The evaluation uses a stratified random train-test split; future evaluation should also test performance on later, unseen time periods.
- Predicted probabilities should be calibrated and validated before use in high-impact operational decisions.

Potential future improvements include:

- Hyperparameter tuning.
- Advanced NLP models such as BERT.
- Temporal model validation.
- Probability calibration.
- Integration into a customer complaint management application.

## 14. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK / Text Processing
- Matplotlib
- Seaborn
- Jupyter Notebook
- Joblib

## 15. Author

**Jitesh Yadav**

GitHub: [JiteshCoder](https://github.com/JiteshCoder/)

---

*This project demonstrates an end-to-end NLP-based text classification workflow for banking customer complaint analysis.*