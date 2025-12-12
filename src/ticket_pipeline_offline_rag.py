import os
import pickle
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# -----------------------------
# Load data
# -----------------------------
# Base directory = folder containing this script ("src")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "synthetic_tickets.csv")
CATEGORY_MODEL_PATH = os.path.join(BASE_DIR, "category_clf_bert.pkl")
SUBCATEGORY_MODEL_PATH = os.path.join(BASE_DIR, "sub_category_clfs_bert.pkl")
LABEL_ENCODERS_PATH = os.path.join(BASE_DIR, "label_encoders.pkl")
SBERT_MODEL_PATH = os.path.join(BASE_DIR, "sbert_model.pkl")

# Load data
df = pd.read_csv(DATA_PATH)
df["text"] = df["title"] + " " + df["description"]

# Load models
with open(CATEGORY_MODEL_PATH, "rb") as f:
    category_clf = pickle.load(f)

with open(SUBCATEGORY_MODEL_PATH, "rb") as f:
    sub_category_clfs = pickle.load(f)

with open(LABEL_ENCODERS_PATH, "rb") as f:
    le_encoders = pickle.load(f)
    le_category = le_encoders["le_category"]
    le_subcategory = le_encoders["le_subcategory"]

with open(SBERT_MODEL_PATH, "rb") as f:
    sbert_model = pickle.load(f)

# -----------------------------
# FAISS index for retrieval
# -----------------------------
ticket_embeddings = sbert_model.encode(df['text'].tolist(), convert_to_numpy=True)
embedding_dim = ticket_embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(ticket_embeddings)

# -----------------------------
# Offline LLM setup
# -----------------------------
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
generator = pipeline("text2text-generation", model=llm_model, tokenizer=tokenizer)

# -----------------------------
# Functions
# -----------------------------
def predict_category_subcategory(ticket_text):
    """Predict hierarchical category & sub-category"""
    X_vec = sbert_model.encode([ticket_text], convert_to_numpy=True)
    cat_label = category_clf.predict(X_vec)[0]
    category = le_category.inverse_transform([cat_label])[0]
    sub_clf = sub_category_clfs[category]
    sub_label = sub_clf.predict(X_vec)[0]
    sub_category = le_subcategory.inverse_transform([sub_label])[0]
    return category, sub_category

def retrieve_similar_solutions(ticket_text, top_k=5, category_filter=None):
    """Retrieve top-k similar solutions with duplicate removal"""
    new_embedding = sbert_model.encode([ticket_text], convert_to_numpy=True)
    
    if category_filter:
        mask = df['category'] == category_filter
        filtered_embeddings = ticket_embeddings[mask.values]
        filtered_df = df[mask].reset_index(drop=True)
        faiss_index = faiss.IndexFlatL2(embedding_dim)
        faiss_index.add(filtered_embeddings)
        distances, indices = faiss_index.search(new_embedding, top_k)
        results = [filtered_df.iloc[idx] for idx in indices[0]]
    else:
        distances, indices = index.search(new_embedding, top_k)
        results = [df.iloc[idx] for idx in indices[0]]

    # Remove duplicate solutions
    unique_solutions = list(dict.fromkeys([r['solution'] for r in results]))
    return unique_solutions[:top_k]

def generate_custom_solution(ticket_text, retrieved_solutions):
    prompt = f"""
You are an IT support assistant.
Write ONE short, clear solution to the ticket.
Do NOT repeat the ticket.
Do NOT repeat the retrieved solutions.
Do NOT say "Ticket", "Retrieved Solutions", or list the solutions again.
Just give the final clean helpful solution.

Ticket:
{ticket_text}

Possible Solutions:
{chr(10).join(['- ' + s for s in retrieved_solutions])}

Final Answer:
"""

    response = generator(
        prompt,
        max_new_tokens=60,
        do_sample=False,   # deterministic, avoids weird outputs
        temperature=0.0,   # more strict & concise
        num_return_sequences=1
    )

    return response[0]["generated_text"].strip()

def process_tickets(tickets):
    """Batch processing of tickets"""
    results = []
    for ticket_text in tickets:
        category, sub_category = predict_category_subcategory(ticket_text)
        retrieved_solutions = retrieve_similar_solutions(ticket_text, category_filter=category)
        custom_solution = generate_custom_solution(ticket_text, retrieved_solutions)
        results.append({
            "ticket": ticket_text,
            "category": category,
            "sub_category": sub_category,
            "retrieved_solutions": retrieved_solutions,
            "custom_solution": custom_solution
        })
    return results

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    new_tickets = [
        "I cannot login, the password reset link does not work.",
        "I want a refund for my last invoice, it was double charged.",
        "The app crashes when I try to open a new order."
    ]

    processed = process_tickets(new_tickets)
    for ticket in processed:
        print("\n---")
        print(f"Ticket: {ticket['ticket']}")
        print(f"Predicted Category: {ticket['category']}")
        print(f"Predicted Sub-Category: {ticket['sub_category']}")
        print("Retrieved Solutions:")
        for sol in ticket['retrieved_solutions']:
            print(f"- {sol}")
        print("Generated Custom Solution:")
        print(ticket['custom_solution'])
