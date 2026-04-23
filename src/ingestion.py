import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv() # This loads your .env file automatically

def ingest_data():
    # 1. Load Google Engineering Docs (Markdown)
    print("Loading Google Docs...")
    google_loader = DirectoryLoader(
        "./data/eng-practices", 
        glob="**/*.md", 
        loader_cls=UnstructuredMarkdownLoader
    )
    google_docs = google_loader.load()
    for doc in google_docs:
        doc.metadata["company"] = "Google"

    # 2. Load Amazon Builder's Library (Web)
    print("Loading Amazon Docs...")
    amazon_urls = [
        "https://aws.amazon.com/builders-library/challenges-with-distributed-systems/",
        "https://aws.amazon.com/builders-library/automating-safe-hands-off-deployments/"
        # Add the rest of the URLs here
    ]
    amazon_loader = WebBaseLoader(amazon_urls)
    amazon_docs = amazon_loader.load()
    for doc in amazon_docs:
        doc.metadata["company"] = "Amazon"

    # 3. Smart Chunking
    # We use a smaller overlap for technical docs to keep context distinct
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    all_splits = text_splitter.split_documents(google_docs + amazon_docs)

    # 4. Create Vector Store
    print(f"Indexing {len(all_splits)} chunks into ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=all_splits, 
        embedding=OpenAIEmbeddings(),
        persist_directory="./chroma_db"
    )
    print("Ingestion Complete.")

if __name__ == "__main__":
    ingest_data()