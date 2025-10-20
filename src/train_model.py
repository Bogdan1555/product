# src/train_model.py

import pandas as pd
import joblib, os, re, unicodedata
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from scipy import sparse

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = unicodedata.normalize("NFKD", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-\+&]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def feature_engineering(s):
    s = s.fillna("").astype(str)
    features = pd.DataFrame()
    features['title_len_chars'] = s.apply(len)
    features['title_len_words'] = s.apply(lambda x: len(x.split()))
    features['has_digits'] = s.apply(lambda x: int(bool(re.search(r"\d", x))))
    features['num_digits'] = s.apply(lambda x: sum(c.isdigit() for c in x))
    features['num_caps_words'] = s.apply(lambda x: sum(1 for w in x.split() if w.isupper()))
    return features

def main():
    df = pd.read_csv("../data/products.csv")
    df['product_title'] = df['product_title'].apply(clean_text)
    df = df.dropna(subset=['category_label'])
    le = LabelEncoder()
    y = le.fit_transform(df['category_label'])
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=20000)
    X_tfidf = tfidf.fit_transform(df['product_title'])
    X_meta = feature_engineering(df['product_title'])
    X_comb = sparse.hstack([X_tfidf, sparse.csr_matrix(X_meta)], format='csr')
    X_train, X_test, y_train, y_test = train_test_split(X_comb, y, test_size=0.2, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    os.makedirs("../models", exist_ok=True)
    joblib.dump(model, "../models/product_cat_model.pkl")
    joblib.dump(tfidf, "../models/vectorizer.pkl")
    joblib.dump(le, "../models/label_encoder.pkl")
    print(" Model salvat în /models")

if __name__ == "__main__":
    main()
