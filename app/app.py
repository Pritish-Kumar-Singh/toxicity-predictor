import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import shap

from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Toxicity Predictor App",
    layout="wide"
)

# -------------------------------
# LOAD PIPELINE
# -------------------------------
with open("../models/tox21_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

models = pipeline["models"]
xgb_models = pipeline["xgb_models"]
scaler = pipeline["scaler"]
selector = pipeline["selector"]
selected_columns = pipeline["selected_columns"]
all_columns = pipeline["all_columns"]
num_features = pipeline["num_features"]
labels = pipeline["labels"]

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)

def compute_esol(mol):
    logp = Descriptors.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rot = Descriptors.NumRotatableBonds(mol)
    aromatic = Descriptors.NumAromaticRings(mol)
    return 0.16 - 0.63*logp - 0.0062*mw + 0.066*rot - 0.74*aromatic

def lipinski(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    violations = 0
    if mw > 500: violations += 1
    if logp > 5: violations += 1
    if hbd > 5: violations += 1
    if hba > 10: violations += 1
    return violations

def veber(mol):
    return 1 if (Descriptors.NumRotatableBonds(mol) <= 10 and Descriptors.TPSA(mol) <= 140) else 0

def ghose(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mr = Descriptors.MolMR(mol)
    atoms = mol.GetNumAtoms()
    violations = 0
    if not (160 <= mw <= 480): violations += 1
    if not (-0.4 <= logp <= 5.6): violations += 1
    if not (40 <= mr <= 130): violations += 1
    if not (20 <= atoms <= 70): violations += 1
    return violations

def egan(mol):
    return 1 if (Descriptors.MolLogP(mol) <= 5.88 and Descriptors.TPSA(mol) <= 131.6) else 0

def muegge(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rings = Descriptors.RingCount(mol)
    return 1 if (200 <= mw <= 600 and logp <= 5 and tpsa <= 150 and rings <= 7) else 0

def smiles_to_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    features = []

    mw = Descriptors.MolWt(mol)
    features.append(mw)
    features.append(Descriptors.MolMR(mol))

    tpsa = Descriptors.TPSA(mol)
    features.append(tpsa)

    features.append(Descriptors.NumHAcceptors(mol))
    features.append(Descriptors.NumHDonors(mol))

    logp = Descriptors.MolLogP(mol)
    features.append(logp)

    logS = compute_esol(mol)
    features.append(logS)

    features.append(lipinski(mol))
    features.append(ghose(mol))
    features.append(veber(mol))
    features.append(egan(mol))
    features.append(muegge(mol))

    bbb = 1 if (tpsa < 90 and 1 < logp < 4 and mw < 450) else 0
    features.append(bbb)

    fp = morgan_gen.GetFingerprint(mol)
    fp_array = np.array(fp)

    features.extend(fp_array)

    return np.array(features)

# -------------------------------
# PIPELINE FUNCTIONS
# -------------------------------
def prepare_input(smiles):
    feat = smiles_to_features(smiles)
    if feat is None:
        return None

    X_new = pd.DataFrame([feat], columns=all_columns)

    X_cont = X_new.iloc[:, :num_features]
    X_bin = X_new.iloc[:, num_features:]

    X_cont_scaled = scaler.transform(X_cont)
    X_processed = np.hstack([X_cont_scaled, X_bin.values])

    X_processed_df = pd.DataFrame(X_processed, columns=all_columns)

    X_selected = selector.transform(X_processed_df)
    X_selected_df = pd.DataFrame(X_selected, columns=selected_columns)

    return X_selected_df

def predict_toxicity(X_selected_df):
    predictions = {}

    for label in labels:
        lgb = models[label].predict_proba(X_selected_df)[0][1]
        xgb = xgb_models[label].predict_proba(X_selected_df)[0][1]
        predictions[label] = (lgb + xgb) / 2

    pred_df = pd.DataFrame([predictions])

    NR_labels = [col for col in labels if col.startswith("NR")]
    SR_labels = [col for col in labels if col.startswith("SR")]

    pred_df["NR_toxicity"] = pred_df[NR_labels].max(axis=1)
    pred_df["SR_toxicity"] = pred_df[SR_labels].max(axis=1)

    return pred_df

# -------------------------------
# UI
# -------------------------------
st.title("Toxicity Predictor App")
st.markdown("Predict molecular toxicity and understand why")

smiles = st.text_input("Enter SMILES string")

if st.button("Predict"):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        st.error("Invalid SMILES string")

    else:
        # ROW 1
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("Molecule")
            st.image(Draw.MolToImage(mol), use_container_width=True)

        with col2:
            X_selected_df = prepare_input(smiles)
            result = predict_toxicity(X_selected_df)

            st.subheader("Predictions")
            st.dataframe(result.T, use_container_width=True)

            nr = result["NR_toxicity"].values[0]
            sr = result["SR_toxicity"].values[0]
            prob = max(nr, sr)

            st.subheader("Risk Level")
            if prob > 0.7:
                st.error("High Risk")
            elif prob > 0.3:
                st.warning("Moderate Risk")
            else:
                st.success("Low Risk")

        # ROW 2
        col3, col4 = st.columns(2)

        with col3:
            st.subheader("NR vs SR Toxicity")
            fig, ax = plt.subplots()
            ax.bar(["NR", "SR"], [nr, sr])
            ax.set_ylim(0, 1)
            st.pyplot(fig, use_container_width=True)

        with col4:
            st.subheader("Feature Importance")

            label = "SR-MMP"
            model = models[label]

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_selected_df)
            shap_val = shap_values[1][0]

            top_idx = np.argsort(np.abs(shap_val))[::-1][:10]

            features = [selected_columns[i] for i in top_idx]
            values = shap_val[top_idx]

            fig, ax = plt.subplots()
            ax.barh(features, values)
            ax.axvline(0)
            ax.invert_yaxis()
            st.pyplot(fig, use_container_width=True)

        # ROW 3
        st.subheader("Interpretation")

        for i in top_idx[:5]:
            feat = selected_columns[i]
            impact = shap_val[i]

            if feat == "LogP":
                st.write("• High lipophilicity increases toxicity" if impact > 0 else "• Low lipophilicity reduces toxicity")
            elif feat == "LogS":
                st.write("• Low solubility increases toxicity" if impact > 0 else "• High solubility reduces toxicity")
            elif feat == "TPSA":
                st.write("• Low polarity increases toxicity" if impact > 0 else "• High polarity reduces toxicity")
            elif "FP_" in feat:
                st.write(f"• Structural fragment {feat} affects toxicity")
            else:
                st.write(f"• {feat} influences toxicity")