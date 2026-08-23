import streamlit as st
import pickle
import numpy as np
from lime.lime_text import LimeTextExplainer

# Configuration de la page
st.set_page_config(page_title="Détecteur de désinformation", page_icon="🔍", layout="centered")

# Chargement des modèles (mis en cache pour ne pas recharger à chaque interaction)
@st.cache_resource
def load_models():
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('model_svc_calibrated.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

vectorizer, model = load_models()

# Pipeline pour LIME (doit prendre du texte brut et retourner des probabilités)
def predict_proba(texts):
    vectors = vectorizer.transform(texts)
    return model.predict_proba(vectors)

explainer = LimeTextExplainer(class_names=['Vrai', 'Faux'])

# Interface
st.title("🔍 Détecteur de désinformation")
st.write("Collez un article ou un texte ci-dessous pour évaluer sa vraisemblance.")

texte_input = st.text_area("Texte à analyser :", height=200, placeholder="Collez votre texte ici...")

if st.button("Analyser", type="primary"):
    if texte_input.strip() == "":
        st.warning("Merci de coller un texte avant d'analyser.")
    else:
        with st.spinner("Analyse en cours..."):
            # Prédiction
            proba = predict_proba([texte_input])[0]
            prediction = np.argmax(proba)
            confiance = proba[prediction] * 100

            # Affichage du résultat
            if prediction == 1:
                st.error(f"⚠️ Ce texte semble être de la **désinformation** (confiance : {confiance:.1f}%)")
            else:
                st.success(f"✅ Ce texte semble être une **information fiable** (confiance : {confiance:.1f}%)")

            # Explicabilité avec LIME
            st.subheader("Mots ayant influencé la décision :")
            with st.spinner("Génération de l'explication..."):
                exp = explainer.explain_instance(texte_input, predict_proba, num_features=10)
                for word, weight in exp.as_list():
                    couleur = "🔴" if weight > 0 else "🟢"
                    st.write(f"{couleur} **{word}** : {weight:.4f}")