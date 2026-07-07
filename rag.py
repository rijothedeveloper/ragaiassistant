import hashlib
import os
from typing import List, Dict, Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()
open_api_key = os.getenv("OPENAI_API_KEY")

if not open_api_key:
    raise ValueError("open_api_key is required")

openai_client = OpenAI(api_key=open_api_key)

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    device="cpu"
)

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="pdf_documents",
    embedding_function=embedding_function
)


def extract_text_from_pdf(pdf_file) -> List[Dict[str, Any]]:
    """
    Extract text page by page from uploaded PDF.
    Returns list of pages with page number and text.
    """
    reader = PdfReader(pdf_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(
                {
                    "page_number": page_number,
                    "text": text
                }
            )
    return pages

def chunk_pdf_pages(
    pages: List[Dict[str, Any]],
    source_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> List[Dict[str, Any]]:
    """
    Split PDF page text into smaller chunks.
    Keeps source file name and page number in metadata.
    """
    chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    for page in pages:
        page_number = page["page_number"]
        page_text = page["text"]

        split_text = splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(split_text):
            if chunk_text.strip():
                chunks.append(
                    {
                        "text": chunk_text,
                        "metadata": {
                            "source_name": source_name,
                            "page_number": page_number,
                            "chunk_index": chunk_index,
                        }
                    }
                )
    return chunks

def make_chunk_id(source_name: str, page: int, chunk_index: int, text: str) -> str:
    """
    Create stable unique ID for each chunk.
    """

    raw = f"{source_name}-{page}-{chunk_index}-{text}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def add_pdf_to_chroma(pdf_file, source_name: str) -> int:
    """
    Full ingestion process:
    PDF -> text -> chunks -> embeddings -> ChromaDB
    """

    pages = extract_text_from_pdf(pdf_file)

    if not pages:
        return 0

    chunks = chunk_pdf_pages(
        pages=pages,
        source_name=source_name
    )

    if not chunks:
        return 0

    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    ids = [
        make_chunk_id(
            source_name=chunk["metadata"]["source_name"],
            page=chunk["metadata"]["page_number"],
            chunk_index=chunk["metadata"]["chunk_index"],
            text=chunk["text"]
        )
        for chunk in chunks
    ]

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    return len(chunks)

def retrieve_context(query: str, n_results: int = 4) -> List[Dict[str, Any]]:
    """
    Search ChromaDB for top matching chunks.
    """

    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )

    retrieved_chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, distance in zip(documents, metadatas, distances):
        retrieved_chunks.append(
            {
                "text": doc,
                "metadata": meta,
                "distance": distance
            }
        )

    return retrieved_chunks


def build_prompt(query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
    """
    Build prompt for OpenAI LLM using retrieved PDF chunks.
    """

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"].get("source", "unknown")
        page = chunk["metadata"].get("page", "unknown")

        context_parts.append(
            f"""
    Context {i}
    Source: {source}
    Page: {page}
    Text:
    {chunk["text"]}
    """
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
    You are a helpful assistant answering questions from PDF documents.

    Use only the provided context to answer.
    If the answer is not found in the context, say:
    "I don't know based on the uploaded documents."

    Include source page numbers when possible.

    Question:
    {query}

    Context:
    {context}
    """

    return prompt

def ask_openai(query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
    """
    Send question + retrieved context to OpenAI.
    """

    prompt = build_prompt(query, retrieved_chunks)

    response = openai_client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text

def answer_question(query: str) -> Dict[str, Any]:
    """
    Main RAG function:
    query -> retrieve chunks -> send to LLM -> return answer
    """

    retrieved_chunks = retrieve_context(query, n_results=4)

    if not retrieved_chunks:
        return {
            "answer": "I don't know based on the uploaded documents.",
            "sources": []
        }

    answer = ask_openai(query, retrieved_chunks)

    sources = [
        {
            "source": chunk["metadata"].get("source"),
            "page": chunk["metadata"].get("page"),
            "distance": chunk["distance"]
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": answer,
        "sources": sources
    }

