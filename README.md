# Intelligent Ticket Routing

This is a Python project for **Intelligent Ticket Routing** using SBERT and other ML models.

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
