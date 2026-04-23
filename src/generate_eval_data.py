import json
import os
import random
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

# We use Pydantic to force the LLM to return perfectly formatted JSON
class QAPair(BaseModel):
    question: str = Field(description="A highly specific engineering question based on the text.")
    ground_truth: str = Field(description="The exact, factual answer based ONLY on the text provided.")

def generate_synthetic_eval_data(num_questions: int = 5):
    print("1. Connecting to Database...")
    vectorstore = Chroma(persist_directory="./chroma_db")
    db_data = vectorstore.get()
    
    # Grab all texts and their metadata
    all_chunks = [
        {"text": txt, "source": meta.get("source"), "company": meta.get("company")}
        for txt, meta in zip(db_data['documents'], db_data['metadatas'])
    ]
    
    # Randomly sample chunks to ensure a diverse test set
    sampled_chunks = random.sample(all_chunks, min(num_questions, len(all_chunks)))
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    # We bind the LLM to our Pydantic schema to guarantee valid JSON output
    structured_llm = llm.with_structured_output(QAPair)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a meticulous Data Science QA Engineer. 
        Your task is to read the provided text chunk from an engineering rulebook and generate ONE specific question and its exact answer.
        
        CRITICAL RULES:
        1. The question must be highly specific to the text.
        2. The answer (ground_truth) MUST be extracted directly from the text. DO NOT use outside knowledge. DO NOT guess.
        3. If the text chunk is just code or too fragmented to form a question, output "INVALID" for both fields."""),
        ("human", "Company: {company}\nSource: {source}\n\nText Chunk:\n{text}")
    ])
    
    chain = prompt | structured_llm
    
    eval_dataset = []
    print(f"2. Generating {num_questions} Synthetic Q&A Pairs...")
    
    for i, chunk in enumerate(sampled_chunks, 1):
        print(f"   Processing chunk {i}/{num_questions} from {chunk['company']}...")
        try:
            result = chain.invoke({
                "company": chunk["company"],
                "source": chunk["source"],
                "text": chunk["text"]
            })
            
            if result.question != "INVALID":
                eval_dataset.append(result.model_dump())
        except Exception as e:
            print(f"   Skipping chunk due to parsing error: {e}")

    # Save to the notebooks folder
    output_path = "notebooks/eval_set.json"
    os.makedirs("notebooks", exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(eval_dataset, f, indent=2)
        
    print(f"\nSuccessfully generated {len(eval_dataset)} questions and saved to {output_path}")
    print("MANDATORY: Open eval_set.json and manually review the pairs for accuracy before running Ragas.")

if __name__ == "__main__":
    # Generate 10 questions to build a solid baseline
    generate_synthetic_eval_data(10)