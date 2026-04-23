import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from retriever import get_hybrid_documents
load_dotenv()

def generate_answer(query: str):
    print("1. Executing Hybrid Retrieval...")
    # Fetch the Top 3 highly-vetted documents
    docs = get_hybrid_documents(query)
    
    if not docs:
        print("No relevant documents found.")
        return

    print("\n2. Formatting Context...")
    # Stitch the chunks together, explicitly injecting the source metadata
    formatted_context = "\n\n---\n\n".join([
        f"[Source: {doc.metadata.get('source', 'Unknown')} | Company: {doc.metadata.get('company', 'Unknown')}]\n{doc.page_content}"
        for doc in docs
    ])

    print("3. Generating AI Response...")
    # Initialize GPT-4o
    llm = ChatOpenAI(model="gpt-4o", temperature=0) # Temperature 0 enforces deterministic, factual answers

    # The "Hallucination Control" Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a Senior AI Engineering Architect at a Big Tech company. 
        Your job is to provide authoritative, production-grade engineering advice based STRICTLY on the provided context.
        
        Rules:
        1. You must heavily rely on the provided context.
        2. If the context does not contain the answer, you must explicitly state: "I don't have enough context in the engineering rulebooks to answer this." Do not guess.
        3. You must use inline citations referring to the source files provided in the context (e.g., "According to Google's standards [Source: /review/small-cls.md]...").
        
        Context:
        {context}"""),
        ("human", "{question}")
    ])

    # Chain them together and invoke
    chain = prompt | llm
    
    response = chain.invoke({
        "context": formatted_context,
        "question": query
    })

    print("\n==========================================")
    print("🤖 BIG TECH STANDARDS ADVISOR RESPONSE:")
    print("==========================================\n")
    print(response.content)
    print("\n==========================================")
    return response.content
if __name__ == "__main__":
    test_query = "What are some differences between amazon and google software engineering practices?"
    generate_answer(test_query)