# AI Ticket Classifier

This project implements an AI-powered support ticket classifier and FAQ retriever. It clusters incoming tickets, maps them to relevant categories, and retrieves the most relevant FAQ answer using semantic embeddings.

---

## Features

- **Ticket Clustering**: Groups similar tickets together using KMeans clustering on embeddings.
- **FAQ Retrieval**: Finds the most relevant FAQ answer for each ticket using semantic similarity.
- **Interactive Mode**: Test individual tickets in real-time via the command line.
- **CSV Support**: Process multiple tickets from a CSV file and save results to an output CSV.

---

## Folder Structure

```
AI-Ticket-Classifier/
│── main.py
│── README.md
│── requirements.txt
│── data/
│   ├── tickets.csv
│   └── faq.csv
│── src/
    └── support_ticket_ai/
        └── ticket_model.py
```

---

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Yashkashte5/AI-Ticket-Classifier
cd AI-Ticket-Classifier
```

2. Create a virtual environment:
```bash
python -m venv .venv
```

3. Activate the virtual environment:
- **Windows**:  
```bash
.venv\Scripts\activate
```
- **Linux/Mac**:  
```bash
source .venv/bin/activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage

### Batch Mode (CSV)

```bash
python main.py --tickets data/tickets.csv --faq data/faq.csv --out data/output.csv --n_clusters 2
```

- `--tickets`: Path to the tickets CSV file.
- `--faq`: Path to the FAQ CSV file.
- `--out`: Path to save the output CSV with predicted clusters, categories, and FAQ matches.
- `--n_clusters`: Number of clusters for ticket grouping (default is 2).

### Interactive Mode

```bash
python main.py
```

- Enter a ticket manually when prompted and receive the predicted category and FAQ answer immediately.

---

## CSV Format

### Tickets CSV

```
ticket_id,text
1,I forgot my password
2,I can't log in, as password is incorrect
3,How to see leave balance?
```

### FAQ CSV

```
faq_id,category,question,answer
1,Authentication,How do I reset my password?,"You can reset your password by clicking on the 'Forgot Password' option..."
2,Authentication,I can't log in because my password is incorrect.,"If your password is incorrect, please use the 'Forgot Password' option..."
3,Leave,How can I check my leave balance?,"You can check your leave balance in the HR portal under 'Leave > Leave Balance'..."
```

---

## Requirements

- Python 3.9+
- `pandas`
- `numpy`
- `scikit-learn`
- `sentence-transformers`

Install with:

```bash
pip install -r requirements.txt
```

---

## How it Works

1. Tickets are preprocessed (lowercased, punctuation removed).
2. Each ticket is embedded using a Sentence Transformer (`all-MiniLM-L6-v2`).
3. Tickets are clustered using KMeans.
4. Each cluster is mapped to the closest FAQ category.
5. For each ticket, the most semantically similar FAQ is retrieved.
6. Results can be saved to CSV or viewed interactively.

---

## Author

**Yash Kashte**

