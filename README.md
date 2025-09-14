# 💳 Credit Card Fraud Detection

## 📌 Project Overview
Credit card fraud is a major financial challenge, with billions lost every year.  
This project applies **Machine Learning (ML)** and **Deep Learning (DL)** models to detect fraudulent transactions using the **Kaggle dataset (284K+ records)**.

We compare multiple models — from traditional ML algorithms to advanced **LSTMs** and **Autoencoders** — to build a **robust fraud detection system**.

---

## 📂 Dataset
- Source: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- Transactions: **284,807**
- Features: **30 (V1–V28 PCA features, Time, Amount, Class)**
- Fraud Cases: **492 (0.17%) → Highly imbalanced**

---

## ⚙️ Tech Stack
- **Languages**: Python
- **Libraries**: scikit-learn, XGBoost, TensorFlow/Keras, Pandas, NumPy, Matplotlib, Seaborn
- **Tools**: Jupyter Notebook, Git, Streamlit/Flask (for deployment)

---

## 🧹 Data Preprocessing
- Standardized `Amount` & `Time` features  
- Applied **PCA features (V1–V28)** as provided  
- Train-test split with stratification

---

## 🤖 Models Implemented

### 🔹 Machine Learning Models
- Logistic Regression  
- Decision Tree  
- Random Forest  
- XGBoost  
- Support Vector Machine (SVM)  
- K-Nearest Neighbors (KNN)  

**Best Results (ML):**
- Random Forest & Decision Tree achieved **~99.99% accuracy**  
- High **precision & recall**, minimizing false negatives  

---

## 📊 Model Evaluation

Metrics used: **Accuracy, Precision, Recall, F1-score, AUC-ROC**

| Model            | Accuracy | Precision | Recall | F1-score | AUC   |
|------------------|----------|-----------|--------|----------|-------|
| Logistic Reg.    | 98.7%    | 0.83      | 0.65   | 0.73     | 0.89  |
| Decision Tree    | 99.9%    | 0.94      | 0.91   | 0.92     | 0.98  |
| Random Forest    | 99.99%   | 0.95      | 0.92   | 0.93     | 0.99  |


📌 **Key Insight**:  
- Random Forest gives **highest accuracy**, but  
- Autoencoder & LSTM improve **recall**, which is critical (catching more fraud cases).  

---

## 📈 Visualizations
- Confusion Matrices for each model  
- Feature importance (Random Forest, XGBoost)  

---

# Future Improvements
### 🔹 Deep Learning Models

#### 1️⃣ LSTM (Long Short-Term Memory)
- Designed to capture **sequential transaction patterns**  
- Input reshaped as sequences of 10 transactions  
- Architecture: `LSTM(64) → Dropout → LSTM(32) → Dense(sigmoid)`  
- Optimizer: Adam | Loss: Binary Crossentropy  

#### 2️⃣ Autoencoder (Unsupervised Anomaly Detection)
- Trained **only on non-fraud transactions**  
- Learns to reconstruct "normal" behavior  
- High reconstruction error → Fraudulent transaction  

**Steps:**
1. Train Autoencoder on class `0` (non-fraud)  
2. Compute reconstruction error for all transactions  
3. Threshold (95th percentile) → classify anomalies  

---
