#-------------------------------------------------------------------------
# AUTHOR: Faiyaz Chowdhury 
# FILENAME: vsm_search.py
# SPECIFICATION: Implements a Vector Space Model search engine, computes Cosine Similarity, and ranks queries by AP.
# FOR: CS 5180- Assignment #3
# TIME SPENT: 1-2 hours
#-----------------------------------------------------------*/
# importing required libraries
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Helper functions to guarantee loading works whether files use commas, tabs, or spaces
def load_docs_or_queries(filepath, cols):
    try:
        df = pd.read_csv(filepath, on_bad_lines='error')
        if len(df.columns) == 2:
            return df
        raise ValueError("Invalid column count")
    except Exception:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        data = [line.strip().split(maxsplit=1) for line in lines[1:] if line.strip()]
        return pd.DataFrame(data, columns=cols)

def load_judgments(filepath):
    try:
        df = pd.read_csv(filepath, on_bad_lines='error')
        if len(df.columns) == 3:
            return df
        raise ValueError("Invalid column count")
    except Exception:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        data = [line.strip().split()[:3] for line in lines[1:] if line.strip()]
        return pd.DataFrame(data, columns=['query_id', 'doc_id', 'judgment'])


# ---------------------------------------------------------
# 1. Load the input files
# ---------------------------------------------------------
# --> add your Python code here
print("Loading data...")
docs_df = load_docs_or_queries('docs.csv', ['doc_id', 'text'])
queries_df = load_docs_or_queries('queries.csv', ['query_id', 'query_text'])
rel_df = load_judgments('relevance_judgments.csv')

# ---------------------------------------------------------
# 2. Build the TF-IDF matrix for the documents
# ---------------------------------------------------------
# Requirement: remove stopwords only
# --> add your Python code here
vectorizer = TfidfVectorizer(stop_words='english')
doc_matrix = vectorizer.fit_transform(docs_df['text'].tolist())

# Transform queries into the exact same vector space
query_matrix = vectorizer.transform(queries_df['query_text'].tolist())

# ---------------------------------------------------------
# 3. Process each query and compute AP values
# ---------------------------------------------------------
# --> add your Python code here
ap_scores = [] # 4. store the AP value for this query (use any data structure you prefer)

for q_idx, row in queries_df.iterrows():
    query_id = row['query_id']
    query_vec = query_matrix[q_idx]
    
    # Calculate cosine similarity
    cos_sim = cosine_similarity(query_vec, doc_matrix).flatten()
    
    # Get document indices sorted by descending similarity
    ranked_indices = np.argsort(cos_sim)[::-1]
    
    # Extract relevant docs for this query from the relevance judgments
    q_judgments = rel_df[rel_df['query_id'] == query_id]
    
    # Extract documents that are designated as 'R' (Relevant)
    relevant_doc_ids = set(q_judgments[q_judgments['judgment'] == 'R']['doc_id'])
    total_relevant = len(relevant_doc_ids)
    
    # -----------------------------------------------------
    # 4. Compute Average Precision (AP)
    # -----------------------------------------------------
    if total_relevant == 0:
        ap_scores.append({'query_id': query_id, 'ap': 0.0})
        continue
        
    running_relevant = 0
    sum_precisions = 0.0
    
    # Iterate through retrieved ranked documents
    for rank_1_based, doc_idx in enumerate(ranked_indices, start=1):
        doc_id = docs_df.iloc[doc_idx]['doc_id']
        
        if doc_id in relevant_doc_ids:
            running_relevant += 1
            precision_at_rank = running_relevant / rank_1_based
            sum_precisions += precision_at_rank
            
    # Calculate final AP for the query
    ap = sum_precisions / total_relevant
    ap_scores.append({'query_id': query_id, 'ap': ap})

# ---------------------------------------------------------
# 5. Sort queries by AP in descending order
# ---------------------------------------------------------
# --> add your Python code here
ap_scores.sort(key=lambda x: x['ap'], reverse=True)

# ---------------------------------------------------------
# 6. Print the sorted queries and their AP scores
# ---------------------------------------------------------
print("====================================================")
print("Queries sorted by Average Precision (AP):")
# --> add your Python code here
for rank, item in enumerate(ap_scores, start=1):
    print(f"Rank {rank}: {item['query_id']} with AP = {item['ap']:.4f}")
