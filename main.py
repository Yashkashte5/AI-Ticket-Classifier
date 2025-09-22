# main.py
import argparse
import pandas as pd
from src.support_ticket_ai.ticket_model import TicketAIModel

def main():
    parser = argparse.ArgumentParser(description="AI Ticket Classifier")
    parser.add_argument("--tickets", type=str, help="Path to tickets CSV (optional if interactive)", default=None)
    parser.add_argument("--faq", type=str, required=True, help="Path to FAQ CSV")
    parser.add_argument("--out", type=str, help="Output CSV file path", default=None)
    parser.add_argument("--n_clusters", type=int, default=2, help="Number of clusters")
    args = parser.parse_args()

    # Load FAQ
    faq_df = pd.read_csv(args.faq)

    # Initialize AI model
    model = TicketAIModel(n_clusters=args.n_clusters)
    model.fit_faq(faq_df)

    # Load tickets from CSV or interactive input
    if args.tickets:
        tickets_df = pd.read_csv(args.tickets)
        ticket_texts = tickets_df['text'].fillna("").tolist()
    else:
        print("Interactive mode: enter tickets (empty line to finish):")
        ticket_texts = []
        while True:
            t = input("Ticket: ")
            if t.strip() == "":
                break
            ticket_texts.append(t)

    if not ticket_texts:
        print("No tickets provided. Exiting.")
        return

    # Predict
    results = model.predict(ticket_texts)

    # Display results
    for i, r in enumerate(results, 1):
        print(f"\nTicket {i}: {r['ticket_text']}")
        print(f"Cluster: {r['cluster']} | Category: {r['cluster_category']}")
        print(f"FAQ Question: {r['faq_question']}")
        print(f"FAQ Answer: {r['faq_answer']}")
        print(f"Similarity: {r['similarity']:.4f}")

    
    if args.out:
        out_df = pd.DataFrame(results)
        out_df.to_csv(args.out, index=False)
        print(f"\nResults saved to {args.out}")

if __name__ == "__main__":
    main()
