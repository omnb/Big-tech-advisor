import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from retriever import get_hybrid_documents

load_dotenv()

# --- Page Config ---
st.set_page_config(
    page_title="Big Tech Standards Advisor",
    page_icon="🏗️",
    layout="centered"
)

st.title("🏗️ Big Tech Engineering Standards Advisor")
st.markdown("Ask production-grade architecture and code-quality questions based on Google and Amazon rulebooks.")

# --- Session State for Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input ---
if prompt := st.chat_input("E.g., How does Amazon handle safe deployments?"):
    
    # 1. Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Process the query
    with st.chat_message("assistant"):
        
        # UI Spinner while the backend works
        with st.spinner("Retrieving engineering standards via Hybrid Search..."):
            docs = get_hybrid_documents(prompt)
            
            if not docs:
                st.error("No relevant documents found in the rulebooks.")
                st.stop()

            # Format the context and build a UI expander to show the sources
            context_texts = []
            with st.expander("📚 View Retrieved Sources", expanded=False):
                for i, doc in enumerate(docs, 1):
                    company = doc.metadata.get('company', 'Unknown')
                    source = doc.metadata.get('source', 'Unknown')
                    st.markdown(f"**Source {i}: {company}** (`{source}`)")
                    st.caption(f"{doc.page_content[:300]}...")
                    
                    context_texts.append(f"[Source: {source} | Company: {company}]\n{doc.page_content}")
            
            formatted_context = "\n\n---\n\n".join(context_texts)

        with st.spinner("Synthesizing architectural advice..."):
            # Initialize LLM with the strict system prompt
            llm = ChatOpenAI(model="gpt-4o", temperature=0)
            
            sys_prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a Senior AI Engineering Architect. 
                Provide authoritative advice based STRICTLY on the provided context.
                If the context does not contain the answer, say "I don't have enough context in the rulebooks to answer this."
                Always cite your sources inline (e.g., [Source: filename.md]).
                
                Context:
                {context}"""),
                ("human", "{question}")
            ])
            
            chain = sys_prompt | llm
            response = chain.invoke({
                "context": formatted_context,
                "question": prompt
            })
            
            # Display final answer
            st.markdown(response.content)
            
            # Save to history
            st.session_state.messages.append({"role": "assistant", "content": response.content})