import pandas as pd
import pickle
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

class SMOTEPipeline:
    def __init__(self, tfidf, model):
        self.tfidf = tfidf
        self.model = model
    def predict(self, X):
        return self.model.predict(self.tfidf.transform(X))
    def predict_proba(self, X):
        return self.model.predict_proba(self.tfidf.transform(X))

DATASET_PATH = "Resume.csv"
df = pd.read_csv(DATASET_PATH)

text_col = None
for col in df.columns:
    if "resume" in col.lower() or "str" in col.lower():
        text_col = col
        break
if text_col is None:
    text_col = df.columns[1]
print(f"Text column: '{text_col}'")

CATEGORY_MAP = {
    "INFORMATION-TECHNOLOGY": "Software Engineer",
    "ENGINEERING":            "Software Engineer",
    "AUTOMOBILE":             "Software Engineer",
    "AVIATION":               "Software Engineer",
    "CONSTRUCTION":           "Software Engineer",
    "BANKING":                "Data Analyst",
    "FINANCE":                "Data Analyst",
    "ACCOUNTANT":             "Data Analyst",
    "BUSINESS-DEVELOPMENT":   "Data Analyst",
    "HEALTHCARE":             "Data Analyst",
    "HR":                     "Data Analyst",
    "AGRICULTURE":            "Data Analyst",
    "DESIGNER":               "Frontend Developer",
    "DIGITAL-MEDIA":          "Frontend Developer",
    "ARTS":                   "Frontend Developer",
    "APPAREL":                "Frontend Developer",
    "BPO":                    "Backend Developer",
    "CONSULTANT":             "Backend Developer",
    "FITNESS":                "Machine Learning Engineer",
    "SALES":                  "DevOps Engineer",
    "PUBLIC-RELATIONS":       "DevOps Engineer",
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s\+\#]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df["hirefit_role"] = df["Category"].map(CATEGORY_MAP)
df = df.dropna(subset=["hirefit_role"])
df["clean_resume"] = df[text_col].apply(clean_text)

print(f"Total: {df.shape[0]}")
print(df["hirefit_role"].value_counts())

le = LabelEncoder()
y = le.fit_transform(df["hirefit_role"])
print(f"Classes: {le.classes_}")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df["clean_resume"], y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train_raw)}, Test: {len(X_test_raw)}")

print("\nApplying TF-IDF...")
tfidf_main = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 3),
    stop_words="english",
    sublinear_tf=True,
    min_df=1
)
X_train_tfidf = tfidf_main.fit_transform(X_train_raw)
X_test_tfidf  = tfidf_main.transform(X_test_raw)

print("Applying SMOTE...")
smote = SMOTE(random_state=42, k_neighbors=3)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_tfidf, y_train)
print(f"After SMOTE: {X_train_balanced.shape[0]} samples")

unique, counts = np.unique(y_train_balanced, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {le.inverse_transform([u])[0]}: {c}")

print("\nTraining Algorithm 1 - SVM...")
svm = SVC(kernel="linear", C=5.0, probability=True, random_state=42)
svm.fit(X_train_balanced, y_train_balanced)
svm_pred = svm.predict(X_test_tfidf)
svm_acc  = accuracy_score(y_test, svm_pred)
print(f"SVM Accuracy: {svm_acc * 100:.2f}%")
print(classification_report(y_test, svm_pred, target_names=le.classes_))

print("\nTraining Algorithm 2 - Logistic Regression...")
lr = LogisticRegression(C=10.0, max_iter=3000, solver="saga", random_state=42)
lr.fit(X_train_balanced, y_train_balanced)
lr_pred = lr.predict(X_test_tfidf)
lr_acc  = accuracy_score(y_test, lr_pred)
print(f"LR Accuracy: {lr_acc * 100:.2f}%")
print(classification_report(y_test, lr_pred, target_names=le.classes_))

print("\nCombining SVM + LR...")
svm_proba  = svm.predict_proba(X_test_tfidf)
lr_proba   = lr.predict_proba(X_test_tfidf)
avg_proba  = (svm_proba * 0.6) + (lr_proba * 0.4)
final_pred = avg_proba.argmax(axis=1)
final_acc  = accuracy_score(y_test, final_pred)
print(f"\nFinal Combined Accuracy: {final_acc * 100:.2f}%")
print(classification_report(y_test, final_pred, target_names=le.classes_))

svm_wrapped = SMOTEPipeline(tfidf_main, svm)
lr_wrapped  = SMOTEPipeline(tfidf_main, lr)

with open("svm_model.pkl", "wb") as f:
    pickle.dump(svm_wrapped, f)
with open("lr_model.pkl", "wb") as f:
    pickle.dump(lr_wrapped, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
with open("rf_model.pkl", "wb") as f:
    pickle.dump(svm_wrapped, f)
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf_main, f)

print("\nsvm_model.pkl done")
print("lr_model.pkl done")
print("label_encoder.pkl done")