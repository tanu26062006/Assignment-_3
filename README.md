# Assignment-_3
# --- Common Imports for all Tasks ---
# You may need to install these libraries first using pip:
# pip install langchain-community langchain pypdf sentence-transformers chromadb ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings # Example: or HuggingFaceEmbeddings, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma # Example: or FAISS
from langchain_community.llms import Ollama # Example: or ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os # For environment variables or file paths

# --- Configuration (Adjust as per your setup) ---
# IMPORTANT: Replace 'RAG - Assignment.pdf' with the path to your actual document.
# This file must exist in the same directory as this script.
DOCUMENT_PATH = "RAG - Assignment.pdf"

# Specify the LLM and Embedding models you are using.
# For Ollama, ensure you have pulled these models (e.g., 'ollama pull llama2')
OLLAMA_LLM_MODEL = "llama2"
OLLAMA_EMBEDDING_MODEL = "llama2"

# --- Task 3: Setup LangChain RAG Pipeline ---

print("--- Starting RAG Pipeline Setup (Task 3) ---")

# 1. Load and split a PDF document
try:
    loader = PyPDFLoader(DOCUMENT_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from {DOCUMENT_PATH}")
except Exception as e:
    print(f"Error loading document: {e}. Please ensure '{DOCUMENT_PATH}' exists and is readable.")
    exit()

# Split documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)
chunks = text_splitter.split_documents(documents)
print(f"Split document into {len(chunks)} chunks.")

# 2. Convert chunks to embeddings and store in a vector database
# Initialize Embeddings Model (Choose one based on your setup)
# Using Ollama Embeddings:
embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)

# Alternative: HuggingFace Embeddings (uncomment if using)
# from langchain_community.embeddings import HuggingFaceEmbeddings
# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Alternative: OpenAI Embeddings (uncomment if using, requires OPENAI_API_KEY env var)
# from langchain_openai import OpenAIEmbeddings
# embeddings = OpenAIEmbeddings()

# Store embeddings in a vector database (e.g., Chroma)
# Using Chroma DB (in-memory for simplicity, or specify persist_directory for persistence)
vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings)
print("Embeddings stored in ChromaDB (in-memory).")

# Alternative: FAISS (uncomment if using, requires faiss-cpu or faiss-gpu)
# from langchain_community.vectorstores import FAISS
# vector_store = FAISS.from_documents(chunks, embeddings)
# print("Embeddings stored in FAISS (in-memory).")


# 3. Create a retriever from the vector store
retriever = vector_store.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 relevant chunks
print("Retriever created.")

# 4. Initialize the LLM
# Using Ollama LLM:
llm = Ollama(model=OLLAMA_LLM_MODEL)

# Alternative: OpenAI Chat LLM (uncomment if using)
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

print("LLM initialized.")
print("\n--- RAG Pipeline Setup Complete (Task 3) ---")

# --- Task 5: Customize Prompt Template (Defined before chain creation) ---
# This step is placed here so the custom prompt can be used immediately by the QA chain.

print("\n--- Customizing Prompt Template (Task 5) ---")

custom_prompt_template = """
You are a helpful assistant. Use the following pieces of context to answer the user's question.
If you don't know the answer based on the provided context, clearly state that you don't know.
Please cite your sources from the provided context (e.g., "Source: [page number/document name]").
Remember that the information provided is for educational purposes only and should not be considered professional advice.
Please format your answer using bullet points if it's a list, otherwise provide a concise paragraph.

Context: {context}

Question: {question}

Answer:
"""

CUSTOM_PROMPT = PromptTemplate(
    template=custom_prompt_template,
    input_variables=["context", "question"]
)
print("Custom prompt template defined.")


# 5. Create the RetrievalQA chain with the custom prompt
qa_chain_rag = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff", # You can experiment with "map_reduce", "refine"
    retriever=retriever,
    return_source_documents=True, # Essential for logging retrieved chunks in Task 4
    chain_type_kwargs={"prompt": CUSTOM_PROMPT} # Apply the custom prompt
)
print("RetrievalQA chain configured with custom prompt.")
print("\n--- Prompt Customization Complete (Task 5) ---")


# --- Task 4: Test with Queries ---

print("\n--- Starting Query Testing (Task 4) ---")

# Function to run query and log results
def run_query_and_log(query, qa_model, is_rag_test=True):
    print(f"\n--- User Query: {query} ---")
    if is_rag_test:
        response = qa_model.invoke({"query": query})
        answer = response["result"]
        source_documents = response.get("source_documents", []) # Use .get() for safety

        print("\n--- RAG Answer ---")
        print(answer)

        print("\n--- Retrieved Chunks (Source Documents) ---")
        if source_documents:
            for i, doc in enumerate(source_documents):
                source_info = doc.metadata.get('source', 'N/A')
                page_info = doc.metadata.get('page', 'N/A')
                print(f"Chunk {i+1} (Source: {source_info}, Page: {page_info}):")
                print(doc.page_content[:300] + "...") # Print first 300 chars for brevity
        else:
            print("No source documents retrieved.")
    else: # For raw LLM comparison
        print("\n--- Raw LLM Answer (without RAG context) ---")
        # Direct LLM call without context
        raw_llm_response = llm.invoke(f"Answer the following question: {query}")
        print(raw_llm_response)


# Define a list of test queries
test_queries = [
    "What is the motivation behind Retrieval-Augmented Generation?",
    "List the main components of a basic LangChain RAG pipeline.",
    "Compare 'stuff', 'map_reduce', and 'refine' document chain types in LangChain.",
    "What is the role of a vector store in a RAG pipeline?",
    "What are the challenges in training sequence-to-sequence models?" # A query potentially outside the RAG assignment doc
]

# Run queries with RAG (using the chain with the custom prompt)
print("\n--- Testing with RAG Enabled (Custom Prompt) ---")
for q in test_queries:
    run_query_and_log(q, qa_chain_rag, is_rag_test=True)
    print("\n" + "="*80 + "\n") # Separator for clarity

# Run queries with Raw LLM (for comparison)
print("\n--- Testing with Raw LLM (No RAG Context) for Comparison ---")
for q in test_queries:
    run_query_and_log(q, llm, is_rag_test=False) # Pass the raw LLM
    print("\n" + "="*80 + "\n") # Separator for clarity

print("\n--- Query Testing Complete (Task 4) ---")
