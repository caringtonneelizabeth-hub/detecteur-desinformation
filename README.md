# 🔍 Détecteur de désinformation

Application NLP qui évalue si un texte en anglais ressemble à de la désinformation ou à une information fiable, en expliquant les mots ayant influencé la décision.

**Application en ligne :** https://detecteur-desinformation-mrlgft2pdworeyzgkrgunk.streamlit.app

## Sujet du projet

Projet final du cours NLP (TP10) — Sujet A : Détecteur de désinformation.

## Données

Dataset **WELFake** (72 134 articles de news, classification binaire vrai/faux), disponible sur Kaggle : https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification

## Approches utilisées

- **Baseline** : TF-IDF + LinearSVC → 95.9% accuracy
- **Modèle avancé** : DistilBERT fine-tuné → 98.85% accuracy
- **Explicabilité** : LIME (met en évidence les mots influençant la décision)

## Structure du projet
├── app.py # Application Streamlit
├── requirements.txt # Dépendances Python
├── vectorizer.pkl # Vectorizer TF-IDF entraîné
├── model_svc_calibrated.pkl # Modèle LinearSVC calibré (utilisé par l'app)
└── README.md

Le notebook complet (exploration, entraînement DistilBERT, évaluation) est disponible séparément sur Google Colab.

## Comment relancer le projet en local

1. Cloner le dépôt :
```bash
git clone https://github.com/caringtonneelizabeth-hub/detecteur-desinformation.git
cd detecteur-desinformation
```

2. Installer les dépendances :
```bash
pip install -r requirements.txt
```

3. Lancer l'application :
```bash
streamlit run app.py
```

## Limites connues

- Le modèle est entraîné uniquement sur des textes en **anglais** ; les résultats sur d'autres langues ne sont pas fiables.
- Le modèle détecte des **patterns stylistiques** (ton sensationnaliste, vocabulaire) plutôt qu'une vérification factuelle réelle — un texte factuellement correct mais au ton polémique peut être mal classé.

## Auteur

Projet réalisé dans le cadre du cours NLP — Licence, ISI Dakar.