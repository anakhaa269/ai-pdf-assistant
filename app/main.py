import time
import os
import re
import uuid
import sqlite3

import fitz
import faiss
import numpy as np

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from google import genai
from google.genai.types import EmbedContentConfig


# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
DATABASE_PATH = os.path.join(BASE_DIR, "chat_history.db")

os.makedirs(UPLOAD_DIR, exist_ok=True)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
SIMILARITY_THRESHOLD = 0.25

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
EMBEDDING_BATCH_SIZE = 50

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

documents = {}


# =========================================================
# 2. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="AI PDF Assistant",
    description="Ask questions and get answers from uploaded PDF documents.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# 3. DATABASE INITIALIZATION
# =========================================================

def get_database_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    connection = get_database_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            chat_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (chat_id)
                REFERENCES chats(chat_id)
                ON DELETE CASCADE
        )
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_messages_chat_id
        ON messages(chat_id)
    """)

    connection.commit()
    connection.close()


initialize_database()


# =========================================================
# 4. REQUEST MODEL
# =========================================================

class QuestionRequest(BaseModel):
    document_id: str
    question: str
    chat_id: str | None = None


# =========================================================
# 5. PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_pages(pdf_path):
    pages = []

    try:
        pdf_document = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf_document):
            text = page.get_text("text")

            if text.strip():
                pages.append({
                    "page": page_number + 1,
                    "text": text.strip()
                })

        pdf_document.close()

    except Exception as error:
        raise ValueError(f"Could not read PDF: {str(error)}")

    return pages


# =========================================================
# 6. TEXT CHUNKING
# =========================================================

def create_chunks(pages):
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for page_data in pages:
        text = page_data["text"]
        page_number = page_data["page"]

        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "page": page_number,
                    "text": chunk_text
                })

            start += step

    return chunks


# =========================================================
# 7. GEMINI EMBEDDINGS
# =========================================================


def generate_embeddings(texts, task_type):

    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing."
        )

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):

        batch = texts[start:start + EMBEDDING_BATCH_SIZE]

        for attempt in range(4):

            try:

                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=EMBEDDING_DIMENSION
                    )
                )

                if not response.embeddings:
                    raise ValueError(
                        "Gemini returned empty embeddings."
                    )

                for item in response.embeddings:
                    all_embeddings.append(item.values)

                break

            except Exception as error:

                error_message = str(error)

                is_rate_limit = (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED" in error_message
                )

                if is_rate_limit and attempt < 3:

                    wait_time = 22 * (attempt + 1)

                    print(
                        f"Gemini rate limit reached. "
                        f"Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                else:
                    raise

    embeddings = np.asarray(
        all_embeddings,
        dtype="float32"
    )

    if embeddings.ndim != 2 or len(embeddings) != len(texts):
        raise ValueError("Invalid embedding response from Gemini.")

    faiss.normalize_L2(embeddings)

    return embeddings

    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing."
        )

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        if not response.embeddings:
            raise ValueError("Gemini returned empty embeddings.")

        for item in response.embeddings:
            all_embeddings.append(item.values)

    embeddings = np.asarray(all_embeddings, dtype="float32")

    if embeddings.ndim != 2 or len(embeddings) != len(texts):
        raise ValueError("Invalid embedding response from Gemini.")

    faiss.normalize_L2(embeddings)

    return embeddings


# =========================================================
# 8. CREATE FAISS INDEX
# =========================================================

def create_faiss_index(chunks):
    if not chunks:
        raise ValueError("No readable text was found in this PDF.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(
        texts,
        task_type="RETRIEVAL_DOCUMENT"
    )

    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(embeddings)

    return index


# =========================================================
# 9. PAGE NUMBER DETECTION
# =========================================================

def detect_page_number(question):
    patterns = [
        r"\bpage\s*(?:number\s*)?(\d+)\b",
        r"\bpage\s*#\s*(\d+)\b"
    ]

    for pattern in patterns:
        match = re.search(pattern, question, re.IGNORECASE)

        if match:
            return int(match.group(1))

    return None


# =========================================================
# 10. RETRIEVE PAGE CHUNKS
# =========================================================

def retrieve_page_chunks(document, page_number):
    return [
        chunk
        for chunk in document["chunks"]
        if chunk["page"] == page_number
    ]


# =========================================================
# 11. SEMANTIC SEARCH
# =========================================================

def retrieve_relevant_chunks(document, question):
    question_embedding = generate_embeddings(
        [question],
        task_type="RETRIEVAL_QUERY"
    )

    distances, indices = document["index"].search(
        question_embedding,
        min(TOP_K, len(document["chunks"]))
    )

    relevant_chunks = []

    for score, index_position in zip(distances[0], indices[0]):
        if index_position < 0:
            continue

        if score >= SIMILARITY_THRESHOLD:
            chunk = document["chunks"][index_position]

            relevant_chunks.append({
                "page": chunk["page"],
                "text": chunk["text"],
                "similarity": float(score)
            })

    return relevant_chunks


# =========================================================
# 12. SQLITE CHAT HISTORY
# =========================================================

def get_chat_history(chat_id):
    connection = get_database_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT role, content, created_at
        FROM messages
        WHERE chat_id = ?
        ORDER BY id ASC
    """, (chat_id,))

    messages = [dict(row) for row in cursor.fetchall()]

    connection.close()

    return messages


def save_chat_messages(chat_id, document_id, question, answer):
    connection = get_database_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT OR IGNORE INTO chats (
            chat_id, document_id, title
        )
        VALUES (?, ?, ?)
    """, (chat_id, document_id, question[:80]))

    cursor.execute("""
        INSERT INTO messages (chat_id, role, content)
        VALUES (?, ?, ?)
    """, (chat_id, "user", question))

    cursor.execute("""
        INSERT INTO messages (chat_id, role, content)
        VALUES (?, ?, ?)
    """, (chat_id, "assistant", answer))

    cursor.execute("""
        UPDATE chats
        SET updated_at = CURRENT_TIMESTAMP
        WHERE chat_id = ?
    """, (chat_id,))

    connection.commit()
    connection.close()


# =========================================================
# 13. GEMINI ANSWER GENERATION
# =========================================================

def generate_answer(question, context, chat_history):
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing. Check your environment variables."
        )

    history_text = ""

    for message in chat_history[-6:]:
        role = message["role"].upper()
        history_text += f"\n{role}: {message['content']}\n"

    prompt = f"""
You are an intelligent AI PDF Assistant.

Answer the user's question using the supplied PDF content.

RULES:
1. Use the PDF content as your primary source.
2. Give accurate, detailed and well-structured answers.
3. Never invent information.
4. Explain difficult concepts in simple language.
5. Use headings, bullet points and examples when useful.
6. If information is unavailable, clearly say so.
7. Use conversation history to understand follow-up questions.
8. For page-specific questions, explain the supplied page content.
9. If the supplied content is incomplete, mention the limitation.

CONVERSATION HISTORY:
{history_text}

PDF CONTENT:
{context}

USER QUESTION:
{question}

Provide a helpful and accurate answer.
"""

    models_to_try = list(dict.fromkeys([
        GEMINI_MODEL,
        "gemini-3.8-flash",
        "gemini-3.5-flash"
    ]))

    last_error = None

    for model_name in models_to_try:
        try:
            print(f"Trying Gemini model: {model_name}")

            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )

            if response.text:
                print(f"Answer generated using: {model_name}")
                return response.text

            last_error = "Gemini returned an empty response."

        except Exception as error:
            last_error = str(error)
            print(f"Model {model_name} failed: {last_error}")

            if "503" not in last_error and "UNAVAILABLE" not in last_error:
                break

    raise HTTPException(
        status_code=503,
        detail=f"Gemini generation failed: {last_error}"
    )


# =========================================================
# 14. HOME ROUTE
# =========================================================

@app.get("/")
def home():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "index.html")
    )


# =========================================================
# 15. FRONTEND FILE ROUTES
# =========================================================

@app.get("/style.css")
def frontend_css():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "style.css"),
        media_type="text/css"
    )


@app.get("/script.js")
def frontend_javascript():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "script.js"),
        media_type="application/javascript"
    )


# =========================================================
# 16. HEALTH CHECK
# =========================================================

@app.get("/api/health")
def health_check():
    return {
        "status": "success",
        "message": "AI PDF Assistant backend is running."
    }


# =========================================================
# 17. GEMINI TEST
# =========================================================

@app.get("/api/gemini-test")
def gemini_test():
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing."
        )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents="Reply with: Gemini connection successful."
        )

        return {
            "status": "success",
            "response": response.text
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =========================================================
# 18. EMBEDDING TEST
# =========================================================

@app.get("/api/embedding-test")
def embedding_test():
    try:
        embedding = generate_embeddings(
            ["Testing the embedding model"],
            task_type="RETRIEVAL_QUERY"
        )

        return {
            "status": "success",
            "embedding_dimension": int(embedding.shape[1]),
            "model": EMBEDDING_MODEL
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =========================================================
# 19. UPLOAD PDF
# =========================================================

@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    document_id = str(uuid.uuid4())

    pdf_path = os.path.join(
        UPLOAD_DIR,
        f"{document_id}.pdf"
    )

    try:
        pdf_document = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        total_pages = len(pdf_document)
        pdf_document.close()

        if total_pages == 0:
            raise HTTPException(
                status_code=400,
                detail="The PDF contains no pages."
            )

        with open(pdf_path, "wb") as pdf_file:
            pdf_file.write(file_bytes)

        pages = extract_pdf_pages(pdf_path)

        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No readable text found. The PDF may be scanned."
            )

        chunks = create_chunks(pages)
        index = create_faiss_index(chunks)

        documents[document_id] = {
            "document_id": document_id,
            "filename": file.filename,
            "file_path": pdf_path,
            "total_pages": total_pages,
            "chunks": chunks,
            "index": index
        }

        return {
            "status": "success",
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": total_pages,
            "total_chunks": len(chunks),
            "total_embeddings": index.ntotal,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "message": "PDF uploaded and processed successfully."
        }

    except HTTPException:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)
        raise

    except Exception as error:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(error)}"
        )


# =========================================================
# 20. GET UPLOADED DOCUMENTS
# =========================================================

@app.get("/api/documents")
def get_documents():
    result = []

    for document_id, document in documents.items():
        result.append({
            "document_id": document_id,
            "filename": document["filename"],
            "total_pages": document["total_pages"]
        })

    return {
        "status": "success",
        "documents": result
    }


# =========================================================
# 21. ASK QUESTION
# =========================================================

@app.post("/api/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    document_id = request.document_id

    if document_id not in documents:
        raise HTTPException(
            status_code=404,
            detail="Document not found. Please upload the PDF again."
        )

    document = documents[document_id]
    chat_id = request.chat_id

    if chat_id:
        connection = get_database_connection()
        cursor = connection.cursor()

        cursor.execute("""
            SELECT document_id
            FROM chats
            WHERE chat_id = ?
        """, (chat_id,))

        existing_chat = cursor.fetchone()
        connection.close()

        if existing_chat is None:
            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        if existing_chat["document_id"] != document_id:
            raise HTTPException(
                status_code=400,
                detail="This chat belongs to a different document."
            )

    else:
        chat_id = str(uuid.uuid4())

    requested_page = detect_page_number(question)

    if requested_page is not None:
        if requested_page < 1 or requested_page > document["total_pages"]:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid page number. "
                    f"This PDF contains {document['total_pages']} pages."
                )
            )

        retrieved_chunks = retrieve_page_chunks(
            document,
            requested_page
        )

        retrieval_mode = "page"

        if not retrieved_chunks:
            raise HTTPException(
                status_code=404,
                detail=f"No readable text was found on page {requested_page}."
            )

    else:
        retrieved_chunks = retrieve_relevant_chunks(
            document,
            question
        )

        retrieval_mode = "semantic"

        if not retrieved_chunks:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No sufficiently relevant content was found "
                    "in the PDF for this question."
                )
            )

    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"PAGE {chunk['page']}:\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    chat_history = get_chat_history(chat_id)

    answer = generate_answer(
        question,
        context,
        chat_history
    )

    save_chat_messages(
        chat_id,
        document_id,
        question,
        answer
    )

    source_pages = sorted({
        chunk["page"]
        for chunk in retrieved_chunks
    })

    return {
        "status": "success",
        "chat_id": chat_id,
        "document_id": document_id,
        "filename": document["filename"],
        "question": question,
        "answer": answer,
        "model": GEMINI_MODEL,
        "retrieval_mode": retrieval_mode,
        "source_pages": source_pages,
        "retrieved_chunks": len(retrieved_chunks)
    }


# =========================================================
# 22. GET ALL SAVED CHATS
# =========================================================

@app.get("/api/chats")
def get_all_chats(document_id: str | None = None):
    connection = get_database_connection()
    cursor = connection.cursor()

    if document_id:
        cursor.execute("""
            SELECT *
            FROM chats
            WHERE document_id = ?
            ORDER BY updated_at DESC
        """, (document_id,))
    else:
        cursor.execute("""
            SELECT *
            FROM chats
            ORDER BY updated_at DESC
        """)

    chats = [dict(row) for row in cursor.fetchall()]

    connection.close()

    return {
        "status": "success",
        "chats": chats
    }


# =========================================================
# 23. GET MESSAGES FROM ONE CHAT
# =========================================================

@app.get("/api/chats/{chat_id}")
def get_one_chat(chat_id: str):
    connection = get_database_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM chats
        WHERE chat_id = ?
    """, (chat_id,))

    chat = cursor.fetchone()

    if chat is None:
        connection.close()

        raise HTTPException(
            status_code=404,
            detail="Chat not found."
        )

    cursor.execute("""
        SELECT id, role, content, created_at
        FROM messages
        WHERE chat_id = ?
        ORDER BY id ASC
    """, (chat_id,))

    messages = [dict(row) for row in cursor.fetchall()]

    connection.close()

    return {
        "status": "success",
        "chat": dict(chat),
        "messages": messages
    }
