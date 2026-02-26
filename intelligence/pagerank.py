"""
intelligence/pagerank.py
────────────────────────
Implements a LexRank/TextRank style algorithm to score documents based on 
cross-source corroboration (consensus). 

It builds a semantic similarity graph of all retrieved documents and runs 
PageRank to assign high scores to documents that are highly central and
corroborated by other sources.
"""
from __future__ import annotations

import logging
from typing import List, Dict, Any

import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

def compute_pagerank_scores(
    documents: List[str], 
    similarity_threshold: float = 0.1, 
    damping_factor: float = 0.85
) -> List[float]:
    """
    Computes PageRank (consensus) scores for a list of documents.
    
    Parameters
    ----------
    documents : List of text strings to compare against each other.
    similarity_threshold : Minimum cosine similarity to construct a graph edge.
    damping_factor : The PageRank damping factor (probability of continuing the random walk).
    
    Returns
    -------
    List of float scores corresponding to the input documents.
    Scores sum to 1.0 (or 0.0 if empty/failed).
    """
    if not documents:
        return []
        
    num_docs = len(documents)
    # If there's only 1 or 2 documents, PageRank isn't meaningful.
    if num_docs <= 2:
        return [1.0 / num_docs] * num_docs
        
    try:
        # 1. Compute TF-IDF matrix for all documents
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(documents)
        
        # 2. Compute Pairwise Cosine Similarity (Adjacency Matrix)
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # 3. Build the graph
        nx_graph = nx.Graph()
        nx_graph.add_nodes_from(range(num_docs))
        
        for i in range(num_docs):
            for j in range(num_docs):
                # Don't add self-loops
                if i != j:
                    score = similarity_matrix[i][j]
                    if score >= similarity_threshold:
                        nx_graph.add_edge(i, j, weight=score)
        
        # 4. Run PageRank algorithm
        # Use weight='weight' so edges with higher similarity pull more rank
        pagerank_scores_dict = nx.pagerank(
            nx_graph, 
            alpha=damping_factor, 
            weight='weight',
            max_iter=100
        )
        
        # Map dictionary back to list in original order
        scores = [pagerank_scores_dict.get(i, 0.0) for i in range(num_docs)]
        return scores
        
    except Exception as e:
        logger.warning(f"PageRank computation failed: {e}. Defaulting to uniform scores.")
        return [1.0 / num_docs] * num_docs
