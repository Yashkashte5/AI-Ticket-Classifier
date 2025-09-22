# src/support_ticket_ai/ticket_model.py

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re

class TicketAIModel:
    def __init__(self, embedding_model_name='sentence-transformers/all-MiniLM-L6-v2', n_clusters=2):
        """
        Initialize the AI model for ticket classification.
        """
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.n_clusters = n_clusters
        self.kmeans_model = None
        self.faq_embeddings = None
        self.faq_df = None
        self.cluster_to_category = None

    def preprocess_text(self, text):
        """
        Simple text preprocessing: lowercase, remove punctuation.
        Handles NaN values.
        """
        if not isinstance(text, str):
            text = ""  # convert NaN or non-string to empty string
        text = text.lower()
        import re
        text = re.sub(r"[^\w\s]", "", text)
        return text


    def embed_texts(self, texts):
        """
        Convert list of texts to embeddings.
        """
        texts = [self.preprocess_text(t) for t in texts]
        return self.embedding_model.encode(texts, convert_to_numpy=True)

    def fit_faq(self, faq_df):
        """
        Precompute FAQ embeddings and save.
        """
        self.faq_df = faq_df.copy()
        self.faq_embeddings = self.embed_texts(faq_df['answer'].tolist())

    def cluster_tickets(self, ticket_texts):
        """
        Cluster ticket embeddings using KMeans.
        """
        ticket_embeddings = self.embed_texts(ticket_texts)
        self.kmeans_model = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans_model.fit_predict(ticket_embeddings)
        return clusters, ticket_embeddings

    def map_clusters_to_categories(self):
        """
        Map each cluster to the closest FAQ category.
        """
        cluster_centers = self.kmeans_model.cluster_centers_
        mapping = {}
        for i, center in enumerate(cluster_centers):
            similarities = cosine_similarity([center], self.faq_embeddings)[0]
            best_idx = np.argmax(similarities)
            mapping[i] = self.faq_df.iloc[best_idx]['category']
        self.cluster_to_category = mapping
        return mapping

    def retrieve_faq_for_tickets(self, ticket_embeddings):
        """
        Retrieve the most similar FAQ for each ticket.
        """
        results = []
        for emb in ticket_embeddings:
            sims = cosine_similarity([emb], self.faq_embeddings)[0]
            best_idx = np.argmax(sims)
            best_faq = self.faq_df.iloc[best_idx]
            results.append({
                'faq_question': best_faq['question'],
                'faq_answer': best_faq['answer'],
                'similarity': sims[best_idx]
            })
        return results

    def predict(self, ticket_texts):
        """
        Full pipeline: cluster tickets, map categories, retrieve FAQ answers.
        """
        clusters, ticket_embeddings = self.cluster_tickets(ticket_texts)
        if self.cluster_to_category is None:
            self.map_clusters_to_categories()
        faqs = self.retrieve_faq_for_tickets(ticket_embeddings)
        results = []
        for text, cluster, faq in zip(ticket_texts, clusters, faqs):
            results.append({
                'ticket_text': text,
                'cluster': cluster,
                'cluster_category': self.cluster_to_category.get(cluster, 'Unknown'),
                'faq_question': faq['faq_question'],
                'faq_answer': faq['faq_answer'],
                'similarity': faq['similarity']
            })
        return results
