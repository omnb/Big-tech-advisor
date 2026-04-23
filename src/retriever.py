import os
import logging
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# 1. Silence the HuggingFace warning noise
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

load_dotenv()

# Dynamically calculate the absolute path to the root of the project
# This goes one level up from the /src directory where this file lives
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

def get_hybrid_documents(query: str, top_k: int = 3):
    """Silent, production-ready retrieval pipeline."""
    
    # 1. Connect to Vector Store using the absolute path
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=OpenAIEmbeddings()
    )

    db_data = vectorstore.get()
    docs = [
        Document(page_content=txt, metadata=meta)
        for txt, meta in zip(db_data['documents'], db_data['metadatas'])
    ]
    
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 5
    
    vector_results = vectorstore.similarity_search(query, k=5)
    keyword_results = bm25_retriever.invoke(query)

    fused_scores = {}
    doc_map = {}
    
    def add_to_fusion(results, weight):
        for rank, doc in enumerate(results):
            doc_id = doc.page_content
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
                doc_map[doc_id] = doc
            fused_scores[doc_id] += weight * (1 / (rank + 60))

    add_to_fusion(vector_results, weight=0.7)
    add_to_fusion(keyword_results, weight=0.3)

    reranked_docs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    top_hybrid_docs = [doc_map[doc_id] for doc_id, score in reranked_docs]

    encoder = CrossEncoder("BAAI/bge-reranker-base")
    pairs = [[query, doc.page_content] for doc in top_hybrid_docs]
    scores = encoder.predict(pairs)
    
    for doc, score in zip(top_hybrid_docs, scores):
        doc.metadata["rerank_score"] = score
        
    return sorted(top_hybrid_docs, key=lambda x: x.metadata["rerank_score"], reverse=True)[:top_k]

def test_hybrid_retrieval(query: str):
    """Noisy function for local testing."""
    print(f"Testing Query: '{query}'\n")
    print("Executing pipeline...")
    
    final_docs = get_hybrid_documents(query)

    print("--- TOP 3 RERANKED RESULTS ---")
    for i, doc in enumerate(final_docs, 1):
        print(f"\nResult {i} (Confidence: {doc.metadata['rerank_score']:.2f}):")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Snippet: {doc.page_content[:250]}...\n")

if __name__ == "__main__":
    test_hybrid_retrieval("What is the recommended maximum lines of code (LOC)?")