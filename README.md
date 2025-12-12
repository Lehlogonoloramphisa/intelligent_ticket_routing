# Intelligent Ticket Routing

This is a Python project for **Intelligent Ticket Routing** using **SBERT** (Sentence-BERT) and other machine learning models.  
The goal of the project is to **automatically classify and route incoming support tickets** to the most appropriate team or agent based on the ticket content. This reduces response time, improves efficiency, and ensures that tickets are handled by the right personnel.

---

## Key Features

- **Ticket Classification:** Categorizes incoming support tickets using SBERT embeddings.
- **Automated Routing:** Suggests the best team/agent for a ticket.
- **Customizable Models:** You can replace or retrain the SBERT model for your own datasets.
- **HuggingFace Integration:** Pretrained SBERT model hosted for easy download.

---

## Workflow

The diagram below illustrates the main workflow of the Intelligent Ticket Routing system:

         ┌───────────────────────┐
         │   Incoming Ticket     │
         │  (text, description) │
         └─────────┬────────────┘
                   │
                   ▼
         ┌───────────────────────┐
         │   Preprocessing       │
         │ - Clean text          │
         │ - Tokenize / normalize│
         └─────────┬────────────┘
                   │
                   ▼
         ┌───────────────────────┐
         │   SBERT Embedding     │
         │ - Convert text to     │
         │   vector representations │
         └─────────┬────────────┘
                   │
                   ▼
         ┌───────────────────────┐
         │   ML Classifier       │
         │ - Predict ticket type │
         │ - Suggest routing     │
         └─────────┬────────────┘
                   │
                   ▼
         ┌───────────────────────┐
         │   Routing & Assignment │
         │ - Assign to team/agent│
         │ - Track in system     │
         └───────────────────────┘

---

## Project Structure

intelligent_ticket_routing/
│
├─ src/ # Your Python scripts
├─ notebooks/ # Optional Jupyter notebooks
├─ data/ # Any small datasets
├─ requirements.txt # Project dependencies
├─ README.md
└─ .gitignore

> Virtual environments (`.venv`, `hf_env`) and large models are excluded.  

---

## Setup Instructions

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd intelligent_ticket_routing

Create a virtual environment and activate it:

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate


Install dependencies:

pip install -r requirements.txt

Download Pretrained SBERT Model

The model is hosted on HuggingFace. Install the library if you haven’t already:

pip install huggingface_hub


Then download the model:

from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="Lehlogonoloramphisa/intelligent_ticket_models",
    filename="sbert_model.pkl"
)

print(f"Model downloaded to: {model_path}")

Usage

Run your scripts from src/ or notebooks from notebooks/.
Ensure the model path is correctly set from HuggingFace before running.

Contributing

Feel free to fork and submit pull requests.
Please do not commit large models or virtual environments.

Ensure new dependencies are added to requirements.txt.

Example Workflow
# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download SBERT model
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Lehlogonoloramphisa/intelligent_ticket_models', 'sbert_model.pkl')"

# Run inference on new tickets
python src/inference.py --tickets data/new_tickets.csv
---
## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---
MIT License

Copyright (c) 2025 Lehlogonolo Ramphisa

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


