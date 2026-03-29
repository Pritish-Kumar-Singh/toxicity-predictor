# 🧪 Toxicity Predictor App

An end-to-end machine learning project to predict molecular toxicity using SMILES strings, built completely from scratch.

---

##  Project Overview

This project predicts the toxicity of chemical compounds using the **Tox21 dataset**. It supports multi-label classification where each molecule can belong to multiple toxicity categories.

The application not only predicts toxicity but also explains **why** a molecule is toxic using SHAP-based explainability.

---

##  Key Features

- Predict toxicity from SMILES input  
- Multi-label classification (NR & SR toxicity)  
- Ensemble learning (LightGBM + XGBoost)  
- Feature engineering using RDKit  
- SHAP-based explainability  
- Interactive Streamlit dashboard  
- Molecule visualization  
- Human-readable explanations  

---

##  Project Pipeline

### 1️⃣ Training Phase

- Converted SMILES to numerical features using RDKit:
  - Molecular descriptors (LogP, TPSA, MolWt, etc.)
  - Drug-likeness rules (Lipinski, Ghose, Veber, Egan, Muegge)
  - ESOL (solubility prediction)
  - Morgan Fingerprints (2048-bit)

- Preprocessing:
  - Separated continuous and binary features  
  - Applied scaling to continuous features  
  - Used variance threshold for feature selection  

- Modeling:
  - Trained separate binary classifiers per label  
  - Used:
    - LightGBM  
    - XGBoost  
  - Combined using ensemble averaging  

---

### 2️⃣ Prediction Pipeline (Full Analysis)

- Takes SMILES input  
- Converts into exact same feature space as training  
- Applies:
  - Scaling  
  - Feature selection  
- Generates predictions using ensemble models  
- Aggregates:
  - NR toxicity  
  - SR toxicity  
- Uses SHAP for feature-level explanations  

---

### 3️⃣ Streamlit Application

- User enters SMILES  
- Displays:
  - Molecule structure  
  - Individual toxicity predictions  
  - Risk level (Low / Moderate / High)  
  - NR vs SR comparison  
  - Feature importance (SHAP)  
  - Human-readable interpretation  

---

##  Techniques & Concepts Used

- Multi-label classification  
- Ensemble learning  
- Feature engineering (RDKit)  
- Molecular descriptors & fingerprints  
- Explainable AI (SHAP)  
- Data preprocessing pipelines  
- Model deployment (Streamlit)  
- End-to-end ML workflow  

---

##  Real-World Applications

- Drug discovery and screening  
- Chemical safety assessment  
- Pharmaceutical research  
- Toxicity risk prediction before lab testing  
- Reducing experimental cost and time  

---

## ▶ How to Run This Project

### 1. Clone the repository

```bash
git clone https://github.com/your-username/toxicity-predictor.git
cd toxicity-predictor
```

### 2. Create environment (recommended)

```bash
conda create -n tox21 python=3.10
conda activate tox21
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
cd app
streamlit run app.py
```

---

## 👨 Author

**Pritish Kumar Singh**

- 📧 Email: pritishsinghprf@gmail.com  
- 🔗 LinkedIn: https://www.linkedin.com/in/pritish1298  

---

##  Note

This is a complete end-to-end machine learning project developed independently, covering everything from data processing and model building to deployment and explainability.

---

