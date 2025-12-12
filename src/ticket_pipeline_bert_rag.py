import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------
# Load synthetic tickets
# -----------------------------
df = pd.read_csv("data/synthetic_tickets.csv")
df['text'] = df['title'] + " " + df['description']

# -----------------------------
# Load BERT-based hierarchical classifier
# -----------------------------
with open("src/category_clf_bert.pkl", "rb") as f:
    category_clf = pickle.load(f)

with open("src/sub_category_clfs_bert.pkl", "rb") as f:
    sub_category_clfs = pickle.load(f)

with open("src/le_category.pkl", "rb") as f:
    le_category = pickle.load(f)

with open("src/le_subcategory.pkl", "rb") as f:
    le_subcategory = pickle.load(f)

with open("src/sbert_model.pkl", "rb") as f:
    model = pickle.load(f)

# -----------------------------
# Build FAISS embeddings index
# -----------------------------
ticket_embeddings = model.encode(df['text'].tolist(), convert_to_numpy=True)
embedding_dim = ticket_embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(ticket_embeddings)

# -----------------------------
# Functions
# -----------------------------

def predict_category_subcategory(ticket_text):
    """Predict main category and sub-category for a ticket"""
    # Category
    X_vec = model.encode([ticket_text], convert_to_numpy=True)
    cat_label = category_clf.predict(X_vec)[0]
    category = le_category.inverse_transform([cat_label])[0]

    # Sub-category
    sub_clf = sub_category_clfs[category]
    sub_label = sub_clf.predict(X_vec)[0]
    sub_category = le_subcategory.inverse_transform([sub_label])[0]

    return category, sub_category

def recommend_solution(ticket_text, top_k=3, category_filter=None):
    """Retrieve top-k similar tickets using FAISS"""
    new_embedding = model.encode([ticket_text], convert_to_numpy=True)
    
    if category_filter:
        mask = df['category'] == category_filter
        filtered_embeddings = ticket_embeddings[mask.values]
        if len(filtered_embeddings) == 0:
            filtered_embeddings = ticket_embeddings  # fallback
            filtered_df = df
        else:
            filtered_df = df[mask].reset_index(drop=True)
        faiss_index = faiss.IndexFlatL2(embedding_dim)
        faiss_index.add(filtered_embeddings)
        distances, indices = faiss_index.search(new_embedding, top_k)
        results = [filtered_df.iloc[idx] for idx in indices[0]]
    else:
        distances, indices = index.search(new_embedding, top_k)
        results = [df.iloc[idx] for idx in indices[0]]
    
    # Return solutions
    solution_list = []
    for ticket in results:
        solution_list.append({
            'ticket_id': ticket['ticket_id'],
            'category': ticket['category'],
            'sub_category': ticket['sub_category'],
            'solution': ticket['solution']
        })
    return solution_list

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    new_ticket = "I cannot login, the password reset link does not work."
    
    category, sub_category = predict_category_subcategory(new_ticket)
    print(f"\nPredicted Category: {category}")
    print(f"Predicted Sub-Category: {sub_category}")

    solutions = recommend_solution(new_ticket, top_k=3, category_filter=category)
    print("\nTop Recommended Solutions:")
    for sol in solutions:
        print(f"\nTicket ID: {sol['ticket_id']}")
        print(f"Category: {sol['category']}, Sub-Category: {sol['sub_category']}")
        print(f"Suggested Solution: {sol['solution']}")
