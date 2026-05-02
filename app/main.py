import os
import time
import uuid
import logging
import tempfile
import threading
from typing import Dict, List, Optional
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from google import genai
import ebooklib
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from ebooklib import epub
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from groq import Groq
from tenacity import (
    retry,
    retry_if_exception_type,
    wait_exponential,
    before_log,
)
from docx import Document as DocxDocument
from docx.shared import Pt
from pydantic import BaseModel
from openai import OpenAI


# =============================
# SETUP
# =============================
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# IN-MEMORY BOOK STORE
# =============================
@dataclass
class ChapterRecord:
    index: int                               # 1-based chapter number shown to user
    original_text: str                       # raw extracted text
    simplified_text: Optional[str] = None    # filled in after /simplify-chapter
    status: str = "pending"                  # pending | processing | done | error | cancelled
    tokens_used: dict = field(default_factory=lambda: {"input": 0, "output": 0})

@dataclass
class BookRecord:
    book_id: str
    title: str
    chapters: List[ChapterRecord]
    total_usage: dict = field(default_factory=lambda: {"input": 0, "output": 0})

book_store: Dict[str, BookRecord] = {}
chapter_cancel_signals: Dict[str, threading.Event] = {}
global_stop_signal = threading.Event()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global_stop_signal.clear()
    logger.info("🚀 Server started")
    yield
    logger.info("🛑 Shutdown: cancelling all active tasks")
    global_stop_signal.set()
    for event in chapter_cancel_signals.values():
        event.set()

app = FastAPI(
    lifespan=lifespan,
    title="EPUB Simplifier API",
    description=(
        "Upload an EPUB → preview all chapters → "
        "simplify only the chapters you want → export as EPUB or DOCX."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# LLM CONFIG
# =============================
GROQ_MODEL_ID = os.getenv("MODEL_ID_GROQ", "llama3-8b-8192")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GEMINI_MODEL_ID = os.getenv("MODEL_ID_GEMINI", "gemini-2.0-flash")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_ID = os.getenv("MODEL_PROVIDER_GEMINI")
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL"))


# =============================
# IMPROVED CHUNKING (Force-Split Large Paragraphs)
# =============================
SEPARATOR = "\n\n"

def chunk_text(text: str, max_chars: int = 2000) -> List[str]:
    """
    Splits text into chunks. Includes logic to force-split 
    paragraphs that are longer than max_chars to ensure no skipping.
    """
    paragraphs = text.split(SEPARATOR)
    chunks: List[str] = []
    current_chunk = []
    current_length = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        # If a single paragraph is longer than the limit, split it by sentence
        if len(para) > max_chars:
            sentences = para.replace(". ", ".\n").split("\n")
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence: continue
                
                if current_length + len(sentence) <= max_chars:
                    current_chunk.append(sentence)
                    current_length += len(sentence) + 1
                else:
                    if current_chunk:
                        chunks.append(SEPARATOR.join(current_chunk))
                    current_chunk = [sentence]
                    current_length = len(sentence)
            continue

        # Standard accumulation logic
        if current_length + len(para) <= max_chars:
            current_chunk.append(para)
            current_length += len(para) + 2 
        else:
            if current_chunk:
                chunks.append(SEPARATOR.join(current_chunk))
            current_chunk = [para]
            current_length = len(para)

    if current_chunk:
        chunks.append(SEPARATOR.join(current_chunk))
    return chunks

# =============================
# LLM CALL (tenacity retry)
# =============================
@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=5, max=60),
    before=before_log(logger, logging.DEBUG),
)
def call_llm(prompt: str, previous_tail: str = "") -> tuple[str, dict]:
    """
    Call Groq with context-aware system instructions.
    """
    system_content = (
        "You are a highly knowledgeable teacher and expert storyteller. "
        "Your student is a beginner who wants to read and understand this book. "
        "Rephrase the given chunk in simple and beginner friendly language, "
        "keeping the meaning, length, tone, and humor intact. "
        "Do NOT shorten the text or remove any important ideas. "
        "Maintain consistency with names and events mentioned in the previous sections."
    )
    
    # We pass the previous tail as a reference if it exists
    user_content = prompt
    if previous_tail:
        user_content = f"--- CONTEXT FROM PREVIOUS PART (for consistency) ---\n...{previous_tail}\n\n--- CURRENT PART TO SIMPLIFY ---\n{prompt}"

    if MODEL_ID == 'groq':
        response = groq_client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            temperature=0.5,
        )

        choice = response.choices[0]
        if choice.finish_reason == "length":
            logger.warning("⚠️ Response truncated. Consider reducing max_chars.")

        usage = {
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        }

        return choice.message.content.strip(), usage
    else:
        # Gemini Implementation
        # We assume gemini_model has been initialized globally: 
        # gemini_model = genai.GenerativeModel(model_name="gemini-1.5-flash", system_instruction=system_content)
        
        # If system_instruction wasn't set at initialization, we combine it here:
        response = client.chat.completions.create(
            model="gemini-3-flash-preview", messages=[{"role": "system", "content": system_content},
                {"role": "user", "content": user_content}])

        choice = response.choices[0]
        if choice.finish_reason == "length":
            logger.warning("⚠️ Response truncated. Consider reducing max_chars.")

        usage = {
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        }

        content = choice.message.content

        return content.strip(), usage

def simplify_chunk(chunk: str, book_title: str = "", previous_tail: str = "") -> tuple[str, dict]:
    title_ctx = f" from the book '{book_title}'" if book_title else ""
    prompt = f"Rephrase the following chunk{title_ctx} to the student's level:\n\n{chunk}"
    return call_llm(prompt, previous_tail=previous_tail)

# =============================
# BACKGROUND TASK: single chapter
# =============================
def simplify_chapter_task(book_id: str, chapter_index: int):
    record = book_store.get(book_id)
    if not record:
        logger.error(f"❌ Book {book_id} not found in store")
        return

    chapter = record.chapters[chapter_index - 1]
    chapter.status = "processing"

    cancel_key = f"{book_id}_ch{chapter_index}"
    cancel_event = threading.Event()
    chapter_cancel_signals[cancel_key] = cancel_event

    try:
        chunks = chunk_text(chapter.original_text)
        total_chunks = len(chunks)
        simplified_parts = []
        chapter_usage = {"input": 0, "output": 0}
        
        # Track the tail of the previous simplified output
        last_simplified_tail = ""

        logger.info(f"⚙️ Chapter {chapter_index}: {total_chunks} chunks to process")

        for j, chunk in enumerate(chunks):
            if global_stop_signal.is_set() or cancel_event.is_set():
                logger.info(f"🛑 Chapter {chapter_index} cancelled at chunk {j + 1}/{total_chunks}")
                chapter.status = "cancelled"
                return

            simplified, usage = simplify_chunk(chunk, record.title, previous_tail=last_simplified_tail)
            simplified_parts.append(simplified)
            
            # Capture the last 300 chars of the simplified text to maintain flow in the next chunk
            last_simplified_tail = simplified[-300:] if len(simplified) > 300 else simplified

            chapter_usage["input"] += usage["input"]
            chapter_usage["output"] += usage["output"]

            logger.info(f"   chunk {j + 1}/{total_chunks} done (in={usage['input']} out={usage['output']})")
            time.sleep(1.5)

        chapter.simplified_text = SEPARATOR.join(simplified_parts)
        chapter.tokens_used = chapter_usage
        chapter.status = "done"

        record.total_usage["input"] += chapter_usage["input"]
        record.total_usage["output"] += chapter_usage["output"]

        logger.info(f"✅ Chapter {chapter_index} complete")

    except Exception as e:
        logger.error(f"❌ Chapter {chapter_index} failed: {e}", exc_info=True)
        chapter.status = "error"
    finally:
        chapter_cancel_signals.pop(cancel_key, None)

# =============================
# EPUB HELPERS & BUILDERS
# =============================
def get_book_title(file_path: str) -> str:
    try:
        book = epub.read_epub(file_path, {"ignore_ncx": True})
        metadata = book.get_metadata("DC", "title")
        if metadata: return metadata[0][0]
    except Exception: pass
    return "Untitled"

def extract_chapters(file_path: str) -> List[str]:
    try:
        book = epub.read_epub(file_path, {"ignore_ncx": True})
        chapters = []
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            name = item.get_name().lower()
            if any(x in name for x in ["title", "cover", "nav", "toc"]): continue
            soup = BeautifulSoup(item.get_content(), "html.parser")
            if not soup.body: continue
            paragraphs = [p.get_text().strip() for p in soup.find_all("p") if p.get_text().strip()]
            text = "\n\n".join(paragraphs)
            if len(text.split()) > 50: chapters.append(text)
        return chapters
    except Exception as e:
        logger.error(f"❌ EPUB extraction error: {e}")
        return []

def build_epub(record: BookRecord, chapter_indices: List[int], out_path: str):
    book = epub.EpubBook()
    book.set_identifier(record.book_id)
    book.set_title(f"{record.title} (Simplified)")
    book.set_language("en")
    epub_chapters = []
    for idx in chapter_indices:
        ch = record.chapters[idx - 1]
        if ch.status != "done" or not ch.simplified_text: continue
        html_paragraphs = "\n".join(f"<p>{p.strip()}</p>" for p in ch.simplified_text.split(SEPARATOR) if p.strip())
        content = f"<html><body><h1>Chapter {idx}</h1>\n{html_paragraphs}\n</body></html>"
        epub_ch = epub.EpubHtml(title=f"Chapter {idx}", file_name=f"chapter_{idx}.xhtml", lang="en")
        epub_ch.set_content(content)
        book.add_item(epub_ch)
        epub_chapters.append(epub_ch)
    if not epub_chapters: raise ValueError("No simplified chapters available.")
    book.toc = tuple(epub_chapters)
    book.add_item(epub.EpubNcx()); book.add_item(epub.EpubNav())
    book.spine = ["nav"] + epub_chapters
    epub.write_epub(out_path, book, {})

def build_docx(record: BookRecord, chapter_indices: List[int], out_path: str):
    doc = DocxDocument()
    heading = doc.add_heading(f"{record.title} (Simplified)", level=0)
    heading.alignment = 1
    has_content = False
    for idx in chapter_indices:
        ch = record.chapters[idx - 1]
        if ch.status != "done" or not ch.simplified_text: continue
        doc.add_heading(f"Chapter {idx}", level=1)
        for para in ch.simplified_text.split(SEPARATOR):
            if para.strip():
                p = doc.add_paragraph(para.strip())
                p.style.font.size = Pt(12)
        doc.add_page_break()
        has_content = True
    if not has_content: raise ValueError("No simplified chapters available.")
    doc.save(out_path)

# =============================
# REQUEST MODELS
# =============================
class SimplifyRequest(BaseModel):
    book_id: str
    chapter_index: int

class GenerateOutputRequest(BaseModel):
    book_id: str
    chapter_indices: List[int]
    format: str = "docx"

class CancelChapterRequest(BaseModel):
    book_id: str
    chapter_index: int

# =============================
# API ENDPOINTS
# =============================
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.endswith(".epub"):
        return JSONResponse(status_code=400, content={"error": "EPUB files only"})
    with tempfile.NamedTemporaryFile(delete=False, suffix=".epub") as tmp:
        tmp.write(await file.read()); tmp_path = tmp.name
    try:
        book_title = get_book_title(tmp_path)
        raw_chapters = extract_chapters(tmp_path)
    finally:
        os.remove(tmp_path)
    if not raw_chapters:
        return JSONResponse(status_code=400, content={"error": "No readable chapters found"})
    book_id = str(uuid.uuid4())[:8]
    book_store[book_id] = BookRecord(book_id=book_id, title=book_title, chapters=[ChapterRecord(index=i+1, original_text=t) for i, t in enumerate(raw_chapters)])
    chapter_list = [{"chapter_index": ch.index, "word_count": len(ch.original_text.split()), "preview": ch.original_text[:300].replace("\n", " ") + "...", "status": ch.status} for ch in book_store[book_id].chapters]
    return {"book_id": book_id, "title": book_title, "total_chapters": len(chapter_list), "chapters": chapter_list, "next_step": "POST /simplify-chapter"}

@app.post("/simplify-chapter")
async def simplify_chapter_endpoint(req: SimplifyRequest, background_tasks: BackgroundTasks):
    record = book_store.get(req.book_id)
    if not record: return JSONResponse(status_code=404, content={"error": "Book ID not found"})
    if req.chapter_index < 1 or req.chapter_index > len(record.chapters):
        return JSONResponse(status_code=400, content={"error": "Invalid index"})
    chapter = record.chapters[req.chapter_index - 1]
    if chapter.status == "processing": return JSONResponse(status_code=409, content={"error": "Already processing"})
    if chapter.status == "done": return {"status": "done", "tokens_used": chapter.tokens_used}
    background_tasks.add_task(simplify_chapter_task, req.book_id, req.chapter_index)
    return {"message": f"Started chapter {req.chapter_index}", "poll_endpoint": f"/chapter-status/{req.book_id}/{req.chapter_index}"}

@app.get("/book-status/{book_id}")
async def book_status(book_id: str):
    record = book_store.get(book_id)
    if not record: return JSONResponse(status_code=404, content={"error": "Not found"})
    return {"book_id": book_id, "title": record.title, "total_usage": record.total_usage, "chapters": [{"index": ch.index, "status": ch.status, "tokens": ch.tokens_used} for ch in record.chapters]}

@app.get("/chapter-status/{book_id}/{chapter_index}")
async def chapter_status(book_id: str, chapter_index: int):
    record = book_store.get(book_id)
    if not record or chapter_index < 1 or chapter_index > len(record.chapters):
        return JSONResponse(status_code=404, content={"error": "Not found"})
    ch = record.chapters[chapter_index - 1]
    return {"status": ch.status, "tokens_used": ch.tokens_used}

@app.post("/cancel-chapter")
async def cancel_chapter(req: CancelChapterRequest):
    cancel_key = f"{req.book_id}_ch{req.chapter_index}"
    event = chapter_cancel_signals.get(cancel_key)
    if not event: return JSONResponse(status_code=404, content={"error": "Task not found"})
    event.set()
    return {"message": "Cancellation signal sent"}

@app.post("/generate-output")
async def generate_output(req: GenerateOutputRequest):
    record = book_store.get(req.book_id)
    if not record: return JSONResponse(status_code=404, content={"error": "Not found"})
    safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in record.title)[:40]
    filename = f"{record.book_id}_{safe_title}_simplified.{req.format}"
    out_path = os.path.join(OUTPUT_DIR, filename)
    try:
        if req.format == "epub": build_epub(record, req.chapter_indices, out_path)
        else: build_docx(record, req.chapter_indices, out_path)
    except Exception as e: return JSONResponse(status_code=500, content={"error": str(e)})
    return FileResponse(path=out_path, filename=filename)

@app.get("/files")
def list_files(): return {"files": sorted(os.listdir(OUTPUT_DIR))}

@app.delete("/book/{book_id}")
async def delete_book(book_id: str):
    if book_id in book_store: del book_store[book_id]; return {"message": "Deleted"}
    return JSONResponse(status_code=404, content={"error": "Not found"})

@app.get("/health")
def health(): return {"status": "ok", "books": len(book_store)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)