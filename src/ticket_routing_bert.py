import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sentence_transformers import SentenceTransformer
import pickle

# Load synthetic tickets
df = pd.read_csv("data/synthetic_tickets.csv")
df['text'] = df['title'] + " " + df['description']

# -----------------------------
# Encode labels
# -----------------------------
le_category = LabelEncoder()
df['category_label'] = le_category.fit_transform(df['category'])

le_subcategory = LabelEncoder()
df['sub_category_label'] = le_subcategory.fit_transform(df['sub_category'])

# -----------------------------
# Split data
# -----------------------------
X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    df['text'], df['category_label'], test_size=0.2, random_state=42
)

# -----------------------------
# Load Sentence-BERT model
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')  # fast & good

# Encode ticket texts
X_train_cat_emb = model.encode(X_train_cat.tolist(), convert_to_numpy=True)
X_test_cat_emb = model.encode(X_test_cat.tolist(), convert_to_numpy=True)

# -----------------------------
# Train classifier for main category
# -----------------------------
category_clf = LogisticRegression(max_iter=1000)
category_clf.fit(X_train_cat_emb, y_train_cat)

y_pred_cat = category_clf.predict(X_test_cat_emb)
print("=== Category Prediction ===")
print("Accuracy:", accuracy_score(y_test_cat, y_pred_cat))
print(classification_report(y_test_cat, y_pred_cat, target_names=le_category.classes_))

# -----------------------------
# Train classifier for sub-category (hierarchical)
# -----------------------------
sub_category_clfs = {}
for cat in df['category'].unique():
    df_cat = df[df['category'] == cat]
    X_train_sub, X_test_sub, y_train_sub, y_test_sub = train_test_split(
        df_cat['text'], df_cat['sub_category_label'], test_size=0.2, random_state=42
    )
    
    X_train_sub_emb = model.encode(X_train_sub.tolist(), convert_to_numpy=True)
    X_test_sub_emb = model.encode(X_test_sub.tolist(), convert_to_numpy=True)
    
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_sub_emb, y_train_sub)
    
    y_pred_sub = clf.predict(X_test_sub_emb)
    
    # Fix target_names for classification report
    sub_labels = y_test_sub.unique()
    sub_names = le_subcategory.inverse_transform(sub_labels)
    
    print(f"\n=== Sub-Category Prediction for {cat} ===")
    print("Accuracy:", accuracy_score(y_test_sub, y_pred_sub))
    print(classification_report(y_test_sub, y_pred_sub, labels=sub_labels, target_names=sub_names))
    
    sub_category_clfs[cat] = clf

# -----------------------------
# Save models and encoders
# -----------------------------
with open("src/category_clf_bert.pkl", "wb") as f:
    pickle.dump(category_clf, f)
with open("src/sub_category_clfs_bert.pkl", "wb") as f:
    pickle.dump(sub_category_clfs, f)

# Save encoders together properly
with open("src/label_encoders.pkl", "wb") as f:
    pickle.dump({
        'le_category': le_category,
        'le_subcategory': le_subcategory
    }, f)

with open("src/sbert_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nBERT-based hierarchical classifier saved.")
