# Support Ticket Classification and Priority Prediction

An automated Natural Language Processing (NLP) and Machine Learning (ML) system designed to categorize incoming customer support tickets and predict their urgency (priority) level. 

This project simulates a production-ready decision support pipeline used in modern Customer Relationship Management (CRM) tools, Help-Desks, and Service Platforms to optimize ticketing queues, decrease first-response time, and improve customer support workflows.

---

## 🚀 Business Value & Objective
For growing businesses, manually reviewing, routing, and prioritizing hundreds or thousands of support tickets daily is expensive and slow. 
This project builds a **Decision-Support Pipeline** that:
1. **Reads Raw Tickets**: Ingests customer support email/chat logs.
2. **Automates Classification**: Categorizes them into *Billing, Technical issue, Cancellation request, Product inquiry, or Refund request*.
3. **Predicts Urgency (Priority)**: Classifies priority into *Low, Medium, High, or Critical* to ensure high-priority bugs or server outages are handled first.

---

## 📁 Project Structure
The repository is organized as follows:
```text
Task - 2/
│
├── support_ticket_classification.ipynb  # Jupyter Notebook containing all ML steps (1 to 10)
├── README.md                            # Project documentation (this file)
├── ML_NLP_Study_Guide.md                # Comprehensive ML/NLP study guide
│
# Saved Machine Learning Artifacts (Serialized Models)
├── vectorizer.pkl                       # Trained TF-IDF Vectorizer
├── model_type.pkl                       # Trained Category Classification Model (Logistic Regression)
└── model_priority.pkl                   # Trained Priority Prediction Model (Logistic Regression)
```

---

## 🛠️ How to Set Up and Run

### 1. Install Dependencies
Ensure you have Python installed. Install the required libraries using pip:
```bash
pip install pandas scikit-learn matplotlib seaborn kagglehub[pandas-datasets] jupyter
```

### 2. Run the Notebook
Open VS Code or your terminal in this directory and start Jupyter:
```bash
jupyter notebook support_ticket_classification.ipynb
```
Execute each cell chronologically to load data, pre-process, train models, evaluate, and test custom queries.

---

## 🧠 Technical Workflow

### 1. Data Cleaning & NLP Preprocessing
Before feeding raw sentences into the classifier, we filter out noise:
* **Lowercasing**: Standardizes case (e.g., `Billing` and `billing` become identical).
* **Punctuation Removal**: Drops characters like `!`, `?`, and `,` which do not carry category information.
* **Stopword Removal**: Eliminates common English filler words (e.g., `the`, `is`, `and`, `to`) to focus only on important keywords.

### 2. Feature Engineering (TF-IDF Vectorization)
* Converts text descriptions into numeric representations using **Term Frequency-Inverse Document Frequency (TF-IDF)**.
* Restricts the features to the top `3,000` most critical vocabulary terms.

### 3. Model Building & Training
* **Algorithm**: Multiclass Logistic Regression.
* **Setup**: Splits data (80% Train, 20% Test).
* **Execution**: Two models are trained independently using `scikit-learn`:
  * `model_type` predicting target `Ticket Type`
  * `model_priority` predicting target `Ticket Priority`

---

## 📊 Evaluation & Train/Test Comparison

To evaluate performance and screen for overfitting (where the model memorizes training data but fails on new data), we compare the training and test accuracies:

* **Category Classifier (Ticket Type)**:
  * **Train Accuracy**: ~20.1%
  * **Test Accuracy**: ~19.5%
* **Priority Predictor (Ticket Priority)**:
  * **Train Accuracy**: ~27.2%
  * **Test Accuracy**: ~26.9%

### Confusion Matrix
The notebook generates and plots Confusion Matrices for both models using `seaborn.heatmap`. This visualization maps true categories against predicted categories, showing exactly where the classifiers get confused.

---

## 🔍 Key Data Science Finding
> [!IMPORTANT]
> **Data Quality Insight**: The selected synthetic dataset contained weak mathematical relationships between the ticket descriptions and the target labels. Consequently, the model scores represent random guess baselines (20% for 5 balanced categories; 25% for 4 balanced priorities).
>
> This project demonstrates not only NLP model pipeline development but also the importance of **data quality assessment** in machine learning. In production, resolving this involves curating real-world customer support records or fixing the labeling mappings.

---

## 📋 Sample Pipeline Predictions
Here is how the automated pipeline makes predictions on raw, unseen support queries:

```text
Example Input:
"My payment was deducted but premium subscription is not activated."

Predicted Category:
Billing inquiry

Predicted Priority:
High
--------------------------------------------------
Example Input:
"My screen goes completely black when trying to run the setup application."

Predicted Category:
Technical issue

Predicted Priority:
Critical
```

---

## 💾 Saving & Deployment
The trained vectorizer and classifiers are saved as portable binary files (`.pkl`) using Python's `pickle` library. This allows them to be loaded into production web APIs (like Flask or FastAPI) or dashboard interfaces to make predictions on live customer data in milliseconds without retraining.
