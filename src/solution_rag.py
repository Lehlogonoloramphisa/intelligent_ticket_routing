import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load synthetic tickets
df = pd.read_csv("data/synthetic_tickets.csv")

# Combine title + description as text for embedding
df['text'] = df['title'] + " " + df['description']

# Load Sentence-BERT model
model = SentenceTransformer('all-MiniLM-L6-v2')  # lightweight and fast

# Encode all ticket texts
ticket_embeddings = model.encode(df['text'].tolist(), convert_to_numpy=True)

# Build FAISS index
embedding_dim = ticket_embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(ticket_embeddings)

print(f"FAISS index created with {index.ntotal} tickets.")

# Function to retrieve top-k similar tickets and solutions
def recommend_solution(new_ticket_text, top_k=3):
    new_embedding = model.encode([new_ticket_text], convert_to_numpy=True)
    distances, indices = index.search(new_embedding, top_k)
    
    results = []
    for idx in indices[0]:
        ticket = df.iloc[idx]
        results.append({
            'ticket_id': ticket['ticket_id'],
            'category': ticket['category'],
            'sub_category': ticket['sub_category'],
            'solution': ticket['solution']
        })
    return results

# Example usage
if __name__ == "__main__":
    test_ticket = "I cannot login to my account, it keeps saying incorrect password."
    recommendations = recommend_solution(test_ticket, top_k=3)
    
    print("Top recommended solutions:")
    for rec in recommendations:
        print(f"\nTicket ID: {rec['ticket_id']}")
        print(f"Category: {rec['category']}, Sub-category: {rec['sub_category']}")
        print(f"Suggested Solution: {rec['solution']}")
