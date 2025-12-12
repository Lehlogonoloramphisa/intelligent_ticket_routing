import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle

# Load synthetic tickets
df = pd.read_csv("data/synthetic_tickets.csv")

# Combine title + description for features
df["text"] = df["title"] + " " + df["description"]

# Encode labels
le_category = LabelEncoder()
df["category_label"] = le_category.fit_transform(df["category"])

le_subcategory = LabelEncoder()
df["sub_category_label"] = le_subcategory.fit_transform(df["sub_category"])

# Split dataset for category prediction
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["category_label"], test_size=0.2, random_state=42
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train RandomForest for category
category_clf = RandomForestClassifier(n_estimators=100, random_state=42)
category_clf.fit(X_train_tfidf, y_train)

# Predict and evaluate
y_pred = category_clf.predict(X_test_tfidf)
print("=== Category Prediction ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le_category.classes_))

# Now predict sub-category using hierarchical approach
# Only train sub-category classifier for each main category
sub_category_clfs = {}
for cat in df["category"].unique():
    df_cat = df[df["category"] == cat]
    X_train_sub, X_test_sub, y_train_sub, y_test_sub = train_test_split(
        df_cat["text"], df_cat["sub_category_label"], test_size=0.2, random_state=42
    )
    
    X_train_sub_tfidf = vectorizer.fit_transform(X_train_sub)
    X_test_sub_tfidf = vectorizer.transform(X_test_sub)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_sub_tfidf, y_train_sub)
    
    y_pred_sub = clf.predict(X_test_sub_tfidf)
    
    print(f"\n=== Sub-Category Prediction for {cat} ===")
    print("Accuracy:", accuracy_score(y_test_sub, y_pred_sub))
    # Get unique classes for this sub-category classifier
unique_labels = sorted(df_cat["sub_category_label"].unique())
target_names = le_subcategory.inverse_transform(unique_labels)

print(classification_report(y_test_sub, y_pred_sub, labels=unique_labels, target_names=target_names))

# Save classifier for later
sub_category_clfs[cat] = clf

# Save models for later use
with open("src/category_clf.pkl", "wb") as f:
    pickle.dump(category_clf, f)
with open("src/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("src/sub_category_clfs.pkl", "wb") as f:
    pickle.dump(sub_category_clfs, f)

print("\nModels saved: category_clf.pkl, vectorizer.pkl, sub_category_clfs.pkl")
