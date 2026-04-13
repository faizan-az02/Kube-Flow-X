# 🧠 Kubeflow ML Pipeline — Breast Cancer Classification

A modular, end-to-end machine learning pipeline built using Kubeflow DSL, designed for reproducible experimentation and comparative model analysis on the Breast Cancer Wisconsin dataset.

---

## 🚀 Overview

This project demonstrates the design and execution of a parameterized machine learning pipeline, enabling:

- Automated data processing workflows  
- Model experimentation across multiple algorithms  
- Reproducible results through controlled configurations  
- Structured artifact generation for analysis  

---

## ⚙️ Pipeline Architecture

Data Ingestion → Preprocessing → Model Training → Evaluation

---

## 🧪 Experimentation

The pipeline supports parameterized execution across:

- Random Forest (RF)
- Support Vector Machine (SVM)
- Neural Network (MLP)

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|------|----------|-----------|--------|----------|
| RF   | 0.9561   | 0.9583    | 0.9718 | 0.9650   |
| SVM  | 0.9649   | 0.9589    | 0.9859 | 0.9722   |
| NN   | 0.9737   | 0.9857    | 0.9718 | 0.9787   |

---

## 🔁 Reproducibility

- Controlled random seeds  
- Deterministic preprocessing  
- Consistent pipeline structure  

---

## 📦 Project Structure

.
├── pipeline.py  
├── run_experiments.py  
├── analyze_results.py  
├── pipeline.yaml  
├── metrics_*.csv  
├── confusion_matrix_*.png  
└── model.pkl  

---

## 🛠️ Tech Stack

- Python  
- Kubeflow Pipelines (KFP)  
- Scikit-learn  
- Pandas / NumPy  
- Matplotlib / Seaborn  

---

## 🌱 Extensibility

- Easily extendable to distributed Kubeflow deployments  
- Supports hyperparameter tuning  
- Scalable experimentation design  

---

## 📬 Contact

- GitHub: https://github.com/faizan-az02  
- LinkedIn: https://www.linkedin.com/in/faizan-az02/  
