# src/predict_category.py

import joblib, re, unicodedata, pandas as pd
from scipy import sparse

def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    text = unicodedata.normalize("NFKD", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-\+&]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def feature_engineering(s):
    s = pd.Series(s)
    features = pd.DataFrame()
    features['title_len_chars'] = s.apply(len)
    features['title_len_words'] = s.apply(lambda x: len(x.split()))
    features['has_digits'] = s.apply(lambda x: int(bool(re.search(r"\d", x))))
    features['num_digits'] = s.apply(lambda x: sum(c.isdigit() for c in x))
    features['num_caps_words'] = s.apply(lambda x: sum(1 for w in x.split() if w.isupper()))
    return features

# Încărcare modele
model = joblib.load(r"D:\python\Introduction to Machine Learning using Python\taskuri\task3_ursu\models\product_category_model.pkl")
vectorizer = joblib.load(r"D:\python\Introduction to Machine Learning using Python\taskuri\task3_ursu\models\tfidf_vectorizer.pkl")
label_encoder = joblib.load(r"D:\python\Introduction to Machine Learning using Python\taskuri\task3_ursu\models\label_encoder.pkl")

print(" Model încărcat. Scrie un titlu de produs sau 'exit' pentru a ieși.")

while True:
    title = input("Titlu produs: ").strip()
    if title.lower() == "exit":
        break
    
    # Curățare titlu ca la antrenare
    import re, unicodedata
    def clean_text(text):
        text = str(text)
        text = unicodedata.normalize("NFKD", text)
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s\-\+&]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    clean_title = clean_text(title)
    
    # Folosim **transform**, nu fit_transform!
    X_input = vectorizer.transform([clean_title])
    
    # Predicție
    pred = model.predict(X_input)
    category = label_encoder.inverse_transform(pred)[0]
    print("Categoria prezisă:", category)