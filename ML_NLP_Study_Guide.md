# 📘 The Ultimate ML & NLP Study Guide
## Project: Support Ticket Classification & Priority Prediction

This study guide serves as a comprehensive textbook and code walkthrough of everything you learned during this project. You can open this in VS Code, read it as formatted text (press `Ctrl + Shift + V` in VS Code to open Markdown Preview), or print/export it to a PDF.

---

## 🗺️ Master Curriculum Map
We built a machine learning system that takes raw customer support text, cleans it, transforms it into numerical vectors, and classifies it using two Logistic Regression models.

```mermaid
graph TD
    A[Raw Support Ticket Text] --> B[Data Cleaning & NLP Preprocessing]
    B --> C[TF-IDF Vectorization]
    C --> D[Feature Matrix X]
    D --> E[Model 1: Category Classifier]
    D --> F[Model 2: Priority Predictor]
    E --> G[Predicted Ticket Category]
    F --> H[Predicted Priority Level]
```

---

## 🏛️ Module 1: Core Concepts & Terminology

### 1. What is Natural Language Processing (NLP)?
NLP is a subfield of Artificial Intelligence (AI) that focuses on teaching computers to read, understand, interpret, and generate human languages. 

### 2. Classification vs. Regression
* **Classification**: Predicting a discrete label or category (e.g., classifying a ticket as "Billing" vs. "Technical", or a priority as "High" vs. "Low").
* **Regression**: Predicting a continuous numeric value (e.g., predicting the exact dollar amount of sales, or temperature).
* *Note: "Logistic Regression" is an algorithm used for Classification despite its name.*

### 3. Features vs. Targets (Labels)
* **Features ($X$)**: The inputs or clues we feed into the model to help it learn (e.g., the words in the support ticket).
* **Targets ($y$)**: The outputs we want the model to learn to predict (e.g., `Ticket Type` and `Ticket Priority`).

---

## 🧹 Module 2: Data Cleaning & Preprocessing (NLP)

### Why Clean Text?
Computers see words as exact byte sequences. A computer views `"Refund"`, `"refund"`, and `"refund!"` as three completely different words. Preprocessing standardizes the text so the model focuses only on the core meaning.

### Line-by-Line Code Walkthrough:
```python
import string

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Step 1: Lowercasing
    # Converts 'Help' -> 'help'. Standardizes capitalization.
    text = text.lower()
    
    # Step 2: Remove Punctuation
    # string.punctuation contains chars like !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    # str.maketrans creates a translation table that maps all punctuation to None
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Step 3: Tokenization
    # Splits the string into a list of words: "need help" -> ["need", "help"]
    words = text.split()
    
    # Step 4: Remove Stopwords
    # Stopwords are filler words (e.g. 'the', 'is', 'and') that have no predictive value.
    cleaned_words = [word for word in words if word not in STOPWORDS]
    
    # Step 5: Reconstruction
    # Joins the word list back into a single string separated by spaces
    return " ".join(cleaned_words)
```

---

## 🔢 Module 3: Feature Engineering (TF-IDF)

### Why convert text to numbers?
Machine learning models are mathematical equations. They cannot multiply a matrix by the word "billing". We must convert text to numbers.

### Bag of Words (BoW) vs. TF-IDF
* **Bag of Words**: Counts the frequency of each word in a document.
* **TF-IDF (Term Frequency-Inverse Document Frequency)**: A mathematical scoring system that measures how important a word is to a specific document relative to all documents.

### The Math behind TF-IDF:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$

1. **Term Frequency (TF)**:
   $$\text{TF}(t, d) = \frac{\text{Count of word } t \text{ in ticket } d}{\text{Total words in ticket } d}$$
   *(If "billing" appears 3 times in a short ticket, it is highly relevant to that ticket.)*

2. **Inverse Document Frequency (IDF)**:
   $$\text{IDF}(t, D) = \log\left(\frac{\text{Total number of tickets } D}{\text{Number of tickets containing word } t}\right)$$
   *(If the word "please" appears in all 8,469 tickets, the fraction is $\frac{8469}{8469} = 1$, and $\log(1) = 0$. Its importance is reduced to 0. If "billing" appears in only 100 tickets, its IDF score is high.)*

### Code Walkthrough:
```python
from sklearn.feature_extraction.text import TfidfVectorizer

# max_features=3000 keeps the top 3,000 most predictive words to prevent model bloat
vectorizer = TfidfVectorizer(max_features=3000)

# fit_transform learns the vocabulary (fit) and converts the text to TF-IDF matrix (transform)
X = vectorizer.fit_transform(df['Cleaned_Description'])
```

---

## 🏗️ Module 4: Model Building & Splitting

### Why Split Data?
If we test the model on the same data we trained it on, it will memorize the answers (called **Overfitting**). We split the data into **80% Train** (to learn patterns) and **20% Test** (to evaluate performance on unseen data).

### What is Logistic Regression?
Logistic regression is a classification algorithm. It calculates the probability that a given input belongs to a specific class using the **Sigmoid function** (for binary classification) or **Softmax function** (for multi-class classification):

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

It maps any real-valued number into a probability range between $0$ and $1$.

### Code Walkthrough:
```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y_type, test_size=0.2, random_state=42)

# max_iter=1000 gives the solver up to 1000 steps to converge
# C=1.0 regularizes the model (prevents it from relying too much on any single word)
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train, y_train)
```

---

## 📊 Module 5: Performance Evaluation Metrics

When evaluating classification, accuracy alone can be misleading. We use a **Classification Report** which includes:

1. **Accuracy**:
   $$\text{Accuracy} = \frac{\text{True Positives} + \text{True Negatives}}{\text{Total Predictions}}$$
   *The percentage of total correct predictions.*

2. **Precision**:
   $$\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$$
   *Out of all tickets the model predicted as "Billing", how many were actually Billing? (Measures false alarms).*

3. **Recall (Sensitivity)**:
   $$\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$$
   *Out of all actual "Billing" tickets, how many did the model successfully find? (Measures missed targets).*

4. **F1-Score**:
   $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
   *The harmonic mean of Precision and Recall. It is the best metric for balanced evaluation.*

### 5. Overfitting Detection (Train vs. Test Accuracy)
Recruiters and interviewers will often ask: *"How do you know your model isn't overfitting?"*
To verify this, we compare the model's accuracy on the training data vs. the testing data:
* **Overfitting Case**: Train Accuracy is very high (e.g. 98%), but Test Accuracy is low (e.g. 50%). The model memorized the training details but cannot generalize to new data.
* **Balanced Case**: Train and Test Accuracies are close (e.g., Train Accuracy ~20%, Test Accuracy ~19.5%). While overall performance may be limited by data quality, the model is not overfitted.

### 6. Confusion Matrix Heatmap
A **Confusion Matrix** is a visual grid table layout that compares predicted classes (x-axis) with actual ground-truth classes (y-axis). 
* The diagonal squares represent **correct predictions**.
* Off-diagonal squares represent **misclassifications** (e.g. where a billing inquiry was incorrectly predicted as a technical issue).
* We plot this in Python using `seaborn.heatmap` to visually inspect where our classification errors accumulate.

---

## 🚨 Module 6: Key Finding & Professional Framing

### Framing Low Performance Professionally:
When explaining your results, frame them in a way that highlights your critical analytical skills:

> **Key Finding:**
> The selected synthetic dataset contained weak mathematical relationships between ticket descriptions and target labels, leading to low predictive performance. This project therefore demonstrates not only NLP model pipeline development but also the importance of **data quality assessment** in machine learning.

This highlights to recruiters that you understand the **"Garbage In, Garbage Out" (GIGO)** rule, showing data diagnostics capabilities that are highly sought-after in ML teams.

---

## 💾 Module 7: Serialization & Saving Models

### What is Pickle?
Pickle is a Python module used to serialize (save) and deserialize (load) object structures.

### Why save models?
* We don't want to retrain our model on millions of tickets every time we get a single new ticket.
* Saving it as a `.pkl` file allows us to load the model instantly in a production server (e.g. Flask/FastAPI) and serve predictions in milliseconds.

```python
import pickle

# Save vectorizer
with open('vectorizer.pkl', 'wb') as file:
    pickle.dump(vectorizer, file)

# Save model
with open('model_type.pkl', 'wb') as file:
    pickle.dump(model_type, file)
```

---

## 💡 Quick Tips for Interviews

If a recruiter or interviewer asks you about this project:
1. **Explain the Pipeline**: *"I built an NLP pipeline that cleans raw support ticket texts by lowercasing, removing punctuation, and filtering stopwords. I then extracted numerical features using TF-IDF and trained two multiclass Logistic Regression models to predict ticket categories and priority levels."*
2. **Train/Test Comparison & Visualizations**: *"I evaluated the model using accuracy, precision, recall, and F1 scores. I compared Train/Test accuracy to check for overfitting and visualized class confusion patterns using Seaborn-generated Confusion Matrix Heatmaps."*
3. **Data Quality Awareness (GIGO)**: *"The synthetic Kaggle dataset exhibited random label mappings, causing the baseline accuracy to stay around 20%. Rather than ignoring this, I diagnosed it as a classic 'Garbage In, Garbage Out' constraint, demonstrating that model performance is heavily bound to labeling validity."*
