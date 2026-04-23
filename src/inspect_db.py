import chromadb

def inspect_chroma():
    # 1. Connect to the local database
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # LangChain names its collection "langchain" by default
    collection = client.get_collection("langchain")
    
    # 2. Get the total number of chunks
    count = collection.count()
    print(f"Total chunks in database: {count}\n")
    
    # 3. Peek at the first 2 entries
    # peek() returns the raw text and metadata without needing embeddings
    results = collection.peek(20)
    
    for i in range(len(results['ids'])):
        print(f"--- Chunk ID: {results['ids'][i]} ---")
        print(f"Metadata: {results['metadatas'][i]}")
        # Print the first 200 characters of the document to verify chunking
        print(f"Content Preview: {results['documents'][i][:1000]}...\n")

if __name__ == "__main__":
    inspect_chroma()