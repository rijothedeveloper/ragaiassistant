# PDF RAG Chatbot using OpenAI, MiniLM, ChromaDB, and Streamlit

This project is a simple PDF-based RAG chatbot. Users can upload PDF documents, ask questions, and get answers based on the uploaded PDF content.

The application uses:

- OpenAI as the Large Language Model
- Sentence Transformer MiniLM for generating embeddings
- ChromaDB as a local vector database
- Streamlit for the chat interface
- pypdf for extracting text from PDF files
- LangChain text splitter for chunking PDF text

---

## Project Architecture

```text
PDF Documents
     ↓
Text Extraction
     ↓
Chunking Process
     ↓
MiniLM Embedding Model
     ↓
ChromaDB Vector Database
     ↓
User Query
     ↓
Semantic Retrieval
     ↓
Top-K Relevant Context
     ↓
OpenAI LLM
     ↓
Streamlit Chat Response
