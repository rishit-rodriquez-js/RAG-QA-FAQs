# 🤖 RAG-QA-FAQs: LangChain + ChromaDB + OpenAI FAQ System

A beginner-friendly **Retrieval-Augmented Generation (RAG)** Question & Answer system for company FAQ documents built using **LangChain Expression Language (LCEL)**, **ChromaDB**, and **OpenAI**.

---

## 📌 Features

- **Document Ingestion**: Loads unstructured text documents (`faq.txt`).
- **Text Chunking**: Intelligently splits documents into overlapping passages using `RecursiveCharacterTextSplitter`.
- **Vector Embeddings**: Computes 1,536-dimensional vector representations via OpenAI `text-embedding-3-small`.
- **Vector Database**: Indexes embeddings in an in-memory **ChromaDB** store.
- **Modern LCEL Chain**: Connects ChromaDB retriever to `ChatOpenAI(model="gpt-4o-mini")` with strict context-enforcement prompts.
- **Real-Time Vector Inspection**: Displays query embedding dimensions, sample floating-point arrays, and similarity distance scores directly in the PowerShell terminal.

---

## 📁 Repository Structure

```text
RAG-QA-FAQs/
├── rag_faq.py          # Main RAG pipeline with vector visualizer & interactive CLI
├── faq.txt             # Sample company FAQ document
├── requirements.txt    # Lean dependencies (langchain-core, langchain-openai, chromadb)
├── .env.example        # Environment variable template for OPENAI_API_KEY
├── .gitignore          # Excludes API keys and temporary files
└── README.md           # Documentation
```

---

## ⚡ Quickstart Guide (Windows PowerShell)

### 1. Clone Repository
```powershell
git clone https://github.com/YOUR_USERNAME/RAG-QA-FAQs.git
cd RAG-QA-FAQs
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Set OpenAI API Key
```powershell
$env:OPENAI_API_KEY="sk-proj-your-actual-api-key"
```

### 4. Run the Q&A Application
```powershell
python rag_faq.py
```

---

## 📐 Vector Calculation & Inspection Output

```text
📐=================================================================
      REAL-TIME VECTOR EMBEDDING CALCULATION DEMO
===================================================================
📄 Sample Chunk Text : "1. GENERAL WORK POLICIES & HOURS Q: What are the standard..."
🔢 Vector Dimensions : 1536 dimensions (floating-point numbers)
📏 Vector Magnitude  : 1.000000 (Normalized Unit Vector)
📊 Sample Array (First 8 float values):
   [-0.014231, 0.009841, -0.023154, 0.011204, -0.004812, 0.031924, -0.018412, 0.005123] ... +1528 more numbers
===================================================================
```

---

## 📄 License
MIT License - feel free to use and modify for your own projects!
