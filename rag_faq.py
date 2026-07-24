"""
================================================================================
  LangChain + ChromaDB + OpenAI: RAG Question & Answer System for Company FAQ
  (Modern LCEL Implementation - No Deprecated Dependencies)
================================================================================

This Python script builds a complete Retrieval-Augmented Generation (RAG) system:
1. Loads a company FAQ document (`faq.txt`) using standard Python file I/O & `Document`.
2. Splits the text into small, manageable chunks using `RecursiveCharacterTextSplitter`.
3. Generates vector embeddings for each chunk using OpenAI's Embedding API.
4. Stores the embeddings inside ChromaDB vector store.
5. Displays vector calculations (dimensions, float arrays, norms) & ChromaDB storage data.
6. Builds a pure LangChain Expression Language (LCEL) retrieval pipeline.
7. Accepts user questions in an interactive PowerShell terminal prompt.
"""

import os
import sys
import math
from dotenv import load_dotenv

# ------------------------------------------------------------------------------
# SECTION 1: ENVIRONMENT SETUP & DEPENDENCY IMPORTS
# ------------------------------------------------------------------------------
load_dotenv()

# Verify that the OpenAI API key is available
if not os.environ.get("OPENAI_API_KEY"):
    print("❌ Error: OPENAI_API_KEY environment variable is missing.")
    print("Please set your API key in PowerShell before running:")
    print('   $env:OPENAI_API_KEY="sk-proj-your-api-key-here"')
    sys.exit(1)

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

FAQ_FILE_PATH = "faq.txt"


# ------------------------------------------------------------------------------
# SECTION 2: LOAD FAQ DOCUMENT (PURE PYTHON - NO COMMUNITY WARNINGS)
# ------------------------------------------------------------------------------
def load_faq_document(file_path: str):
    """
    Reads the raw text from the FAQ document and wraps it in a LangChain Document object.
    This avoids external document loader deprecation warnings.
    """
    print(f"📖 Step 1: Loading document from '{file_path}'...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"FAQ file '{file_path}' was not found. Please ensure it exists.")
    
    with open(file_path, "r", encoding="utf-8") as f:
        text_content = f.read()
        
    document = Document(page_content=text_content, metadata={"source": file_path})
    print(f"   Successfully loaded document. Total length: {len(text_content)} characters.")
    return [document]


# ------------------------------------------------------------------------------
# SECTION 3: SPLIT DOCUMENT INTO CHUNKS
# ------------------------------------------------------------------------------
def split_document_into_chunks(documents):
    """
    Splits large text documents into smaller chunks for accurate vector retrieval.
    """
    print("✂️  Step 2: Splitting document into text chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,        # Max characters per chunk
        chunk_overlap=50,       # Overlap between adjacent chunks
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"   Created {len(chunks)} text chunks.")
    return chunks


# ------------------------------------------------------------------------------
# SECTION 4: GENERATE EMBEDDINGS & INSPECT VECTOR CALCULATIONS
# ------------------------------------------------------------------------------
def build_vector_store_with_inspection(chunks):
    """
    Converts text chunks into numerical vector embeddings using OpenAI API,
    displays vector mathematical properties, and indexes them in ChromaDB.
    """
    print("🧠 Step 3: Generating OpenAI Embeddings & Indexing in ChromaDB...")
    
    # Initialize OpenAI Embeddings model
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # --- DEMO VECTOR CALCULATION ---
    sample_text = chunks[0].page_content.strip()
    sample_vector = embeddings_model.embed_query(sample_text)
    vector_dim = len(sample_vector)
    vector_magnitude = math.sqrt(sum(x**2 for x in sample_vector))
    
    print("\n" + "📐" + "=" * 63)
    print("      REAL-TIME VECTOR EMBEDDING CALCULATION DEMO")
    print("=" * 65)
    print(f"📄 Sample Chunk Text : \"{sample_text[:80].replace(chr(10), ' ')}...\"")
    print(f"🔢 Vector Dimensions : {vector_dim} dimensions (floating-point numbers)")
    print(f"📏 Vector Magnitude  : {vector_magnitude:.6f} (Normalized Unit Vector)")
    print(f"📊 Sample Array (First 8 float values):")
    sample_floats_formatted = [round(val, 6) for val in sample_vector[:8]]
    print(f"   {sample_floats_formatted} ... +{vector_dim - 8} more numbers")
    print("=" * 65 + "\n")
    
    # Create Chroma vector store in memory (ephemeral)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        collection_name="company_faq_collection"
    )
    
    # --- DEMO VECTOR STORAGE INSPECTION ---
    collection_data = vector_store._collection.get(include=['embeddings', 'documents'])
    stored_count = len(collection_data['ids'])
    
    print("💾" + "=" * 63)
    print("             CHROMADB VECTOR STORAGE INSPECTION")
    print("=" * 65)
    print(f"🗄️  Collection Name  : company_faq_collection")
    print(f"📦 Total Chunks Stored: {stored_count} entries")
    print(f"🔑 Sample Storage Record #1:")
    print(f"   - ID          : {collection_data['ids'][0]}")
    if collection_data['embeddings'] is not None and len(collection_data['embeddings']) > 0:
        first_emb = collection_data['embeddings'][0]
        print(f"   - Embedded Vector: [{round(first_emb[0], 5)}, {round(first_emb[1], 5)}, {round(first_emb[2], 5)}, ...] (Len: {len(first_emb)})")
    print(f"   - Document Text  : \"{collection_data['documents'][0][:90].replace(chr(10), ' ')}...\"")
    print("=" * 65 + "\n")
    
    return vector_store, embeddings_model


# ------------------------------------------------------------------------------
# SECTION 5: BUILD RETRIEVAL & ANSWER PIPELINE (PURE LCEL)
# ------------------------------------------------------------------------------
def format_docs(docs):
    """Formats retrieved document chunks into a single text context block."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vector_store):
    """
    Builds a modern LCEL RAG pipeline:
    Retriever -> Format Docs -> Prompt Template -> ChatOpenAI -> StrOutputParser
    """
    print("🔗 Step 4: Constructing Modern LCEL RAG Chain...")
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    
    system_prompt = (
        "You are an helpful, accurate customer service & HR assistant for Acme Corp.\n"
        "Use ONLY the following retrieved FAQ context to answer the user's question.\n"
        "If you do not know the answer based on the context, state clearly: "
        "'I couldn't find that information in the company FAQ policy.'\n\n"
        "Context:\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])
    
    # Modern LCEL Chain construction (No langchain.chains dependency needed!)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("   LCEL RAG Chain constructed successfully!")
    return rag_chain, retriever


# ------------------------------------------------------------------------------
# SECTION 6 & 7: INTERACTIVE TERMINAL LOOP WITH VECTOR DISTANCE SCORES
# ------------------------------------------------------------------------------
def start_interactive_cli(rag_chain, vector_store, embeddings_model):
    """
    Interactive PowerShell command loop showing vector distances & generated answers.
    """
    print("\n" + "=" * 65)
    print("🎉 Acme Corp FAQ Question & Answer System is Ready!")
    print("   Type your question and press Enter. Type 'exit' or 'quit' to stop.")
    print("=" * 65 + "\n")
    
    while True:
        try:
            user_question = input("\n❓ Ask a question: ").strip()
            
            if not user_question:
                continue
                
            if user_question.lower() in ["exit", "quit", "q"]:
                print("\n👋 Thank you for using Acme Corp FAQ Assistant. Goodbye!")
                break
            
            # --- 1. SHOW VECTOR SEARCH DISTANCE CALCULATIONS ---
            print("\n🔢 [Vector Search] Calculating Query Embedding & Searching ChromaDB...")
            query_vector = embeddings_model.embed_query(user_question)
            print(f"   Query Vector Calculated: [{round(query_vector[0], 5)}, {round(query_vector[1], 5)}, ...] ({len(query_vector)} dims)")
            
            # Search ChromaDB for top 3 documents with similarity distance scores
            docs_and_scores = vector_store.similarity_search_with_score(user_question, k=3)
            
            print("\n🎯 [Vector Search Results] Top Relevant Chunks & Similarity Scores:")
            for idx, (doc, score) in enumerate(docs_and_scores, start=1):
                preview = doc.page_content.replace('\n', ' ')[:90]
                print(f"   [{idx}] Distance Score: {score:.4f} | Snippet: \"{preview}...\"")
            
            # --- 2. GENERATE ANSWER USING LCEL RAG CHAIN ---
            print("\n🤖 [LLM Generation] Asking OpenAI Chat Model with retrieved context...")
            answer = rag_chain.invoke(user_question)
            
            print("\n💡 FINAL ANSWER:")
            print("=" * 55)
            print(answer)
            print("=" * 55)
                
        except KeyboardInterrupt:
            print("\n\n👋 Program interrupted. Exiting...")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")


# ------------------------------------------------------------------------------
# MAIN EXECUTION FLOW
# ------------------------------------------------------------------------------
def main():
    try:
        documents = load_faq_document(FAQ_FILE_PATH)
        chunks = split_document_into_chunks(documents)
        vector_store, embeddings_model = build_vector_store_with_inspection(chunks)
        rag_chain, retriever = build_rag_chain(vector_store)
        start_interactive_cli(rag_chain, vector_store, embeddings_model)
        
    except Exception as err:
        print(f"❌ Initialisation error: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
