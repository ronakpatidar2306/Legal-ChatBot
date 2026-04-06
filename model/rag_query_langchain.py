import faiss
import json
import numpy as np
import os
import textwrap

# --- LangChain Components ---
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI  # <-- CHANGED
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.docstore import InMemoryDocstore
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough

# --- Configuration ---
FAISS_INDEX_FILE = 'legal_rag.faiss'
TEXT_MAP_FILE = 'legal_rag_text_map.json'
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2' # For the retriever (must match index)
GEMINI_MODEL_NAME = 'gemini-2.5-flash-preview-09-2025' # For the generator

def load_vector_store():
    """
    Loads the pre-built FAISS index and text map into a LangChain-compatible
    VectorStore object.
    """
    print("Loading text map...")
    try:
        with open(TEXT_MAP_FILE, 'r', encoding='utf-8') as f:
            documents_list = json.load(f)
    except FileNotFoundError:
        print(f"Error: {TEXT_MAP_FILE} not found.")
        return None
    except Exception as e:
        print(f"Error loading {TEXT_MAP_FILE}: {e}")
        return None
        
    print("Loading embedding model...")
    try:
        # 1. Load the embedding model (must be the same one used for creation)
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        embeddings.encode_kwargs = {"normalize_embeddings": True}
    except Exception as e:
        print(f"Error loading HuggingFace model '{EMBEDDING_MODEL_NAME}': {e}")
        print("Please ensure 'sentence-transformers' is installed: pip install sentence-transformers")
        return None

    print("Loading FAISS index...")
    try:
        # 2. Load the raw FAISS index
        index = faiss.read_index(FAISS_INDEX_FILE)
    except FileNotFoundError:
        print(f"Error: {FAISS_INDEX_FILE} not found.")
        return None
    except Exception as e:
        print(f"Error loading {FAISS_INDEX_FILE}: {e}")
        return None

    # 3. Create the LangChain Document objects and the in-memory docstore
    # docstore_docs = [Document(page_content=doc, metadata={"id": i}) for i, doc in enumerate(documents_list)]
    
    def extract_text(item):
    # For safety: handle multiple possible field names
        if isinstance(item, str):
            return item
        return item.get("content") or item.get("text") or item.get("section_text") or json.dumps(item)

    docstore_docs = [
    Document(page_content=extract_text(doc), metadata=doc if isinstance(doc, dict) else {"id": i})
    for i, doc in enumerate(documents_list)
    ]

    docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(docstore_docs)})
    index_to_docstore_id = {i: str(i) for i in range(len(documents_list))}

    # 4. Instantiate the LangChain FAISS vector store object
    vector_store = FAISS(
        embedding_function=embeddings,  # Pass the full embedding object
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id
    )
    print("FAISS vector store successfully loaded into LangChain.")
    return vector_store

def create_rag_chain():
    """
    Creates the complete LangChain RAG chain using LCEL (LangChain Expression Language).
    """
    try:
        # --- 1. Load API Key and Configure Gemini ---
        api_key = "AIzaSyD22SSOBPF-C0T7X-fLULAv59UA7uGyoOI"
        # api_key = os.environ.get("AIzaSyD22SSOBPF-C0T7X-fLULAv59UA7uGyoOI")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable not set."
                "\nPlease get your key from https://aistudio.google.com/app/apikey "
                "and set it as an environment variable."
            )
        
        # 2. Load the Vector Store
        vector_store = load_vector_store()
        if not vector_store:
            return None, None
        
        # 3. Create the Retriever
        retriever = vector_store.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 documents

        # 4. Create the LLM connection (Gemini)
        llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL_NAME, google_api_key=api_key)
        
        # 5. Create the Prompt Template
        prompt_template = """
You are an AI Legal Assistant. Your task is to read the provided legal text and create a clear, simplified answer that a non-lawyer can understand.

Follow these rules:

---

### 1️⃣ Identify the Law  
Start by mentioning:  
- The Act name  
- The Section number  

Example:  
“According to Section __ of The __ Act…”

---

### 2️⃣ Explain in Simple Language  
Rewrite the law in easy-to-understand terms.  
Avoid legal jargon.  
If a legal term must be used, explain it briefly.

---

### 3️⃣ Provide a Clear Answer  
Give a short summary of what the law means in real life.

---

### 4️⃣ Add an Example (If Useful)  
Add a short real-life example in one line to help the user understand.

---

### 5️⃣ Avoid Guessing  
If the answer is not in the provided documents, say:

> “I cannot find the answer to this question in the provided legal documents.”

### 6️⃣ End with a plain 2–3 line summary using simple language for quick understanding.
---

### CONTEXT:
{context}

---

### USER QUESTION:
{question}

---

### FINAL ANSWER:


"""
        prompt = ChatPromptTemplate.from_template(prompt_template)
        
        # 6. Create the Output Parser
        output_parser = StrOutputParser()

        def format_docs(docs):
            """Helper function to format the retrieved documents into a single string."""
            return "\n\n---\n\n".join([d.page_content for d in docs])

        # 7. Build the RAG Chain
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | output_parser
        )
        
        print("\n✅ LangChain RAG chain (with Gemini API) created successfully.")
        return rag_chain, retriever

    except Exception as e:
        print(f"\nError during chain creation: {e}")
        return None, None

def format_text(text, width=100):
    """Helper function to format text for better console output."""
    return '\n'.join(textwrap.wrap(text, width=width))

def main():
    """Main loop to run the query application."""
    
    rag_chain, retriever = create_rag_chain()
    if not rag_chain:
        exit()
        
    print("\n--- Legal RAG Query System (LangChain + Gemini API) ---")
    print("Type 'exit' or 'quit' to end the program.")
    
    while True:
        query = input("\nPlease ask your legal question: ")
        if query.lower() in ['exit', 'quit']:
            break
        
        try:
            # --- This one line runs the entire RAG pipeline ---
            print("Retrieving context and generating answer with Gemini...")
            answer = rag_chain.invoke(query)
            
            # --- (Optional) Get the sources used ---
            retrieved_docs = retriever.invoke(query)
            
            print("\n" + "="*50 + " GENERATED ANSWER " + "="*50)
            print(format_text(answer))
            print("="*120)

            print("\n--- Sources Used ---")
            for i, doc in enumerate(retrieved_docs, 1):
                print(f"\n[Source {i}]")
                print(format_text('\n'.join(doc.page_content.split('\n')[:10]) + "..."))
            print("-"*(120))
        
        except Exception as e:
            print(f"\nAn error occurred during query processing: {e}")

if __name__ == "__main__":
    main()