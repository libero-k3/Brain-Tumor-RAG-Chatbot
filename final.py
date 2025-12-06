# app_brain_rag.py
# FastAPI backend cho Brain Tumor RAG Chatbot (HTML front-end)

from __future__ import annotations

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ==========================
# 0. CẤU HÌNH ĐƯỜNG DẪN
# ==========================

# Sửa đường dẫn này theo folder chứa data + models trên máy bạn
BASE_DIR = Path(r"D:/Brain-Tumor-Classification-and-segmentation-main/medchat/data")
PROCESSED_DIR = BASE_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

INDEX_PATH = PROCESSED_DIR / "brain_docs.faiss"
META_PATH  = PROCESSED_DIR / "meta_index.jsonl"
JSONL_PATH = PROCESSED_DIR / "brain_docs.jsonl"

MODEL_PATH = MODELS_DIR / "D:\Brain-Tumor-Classification-and-segmentation-main\medchat\models\qwen2.5-3b-instruct-q4_k_m.gguf"  # sửa tên nếu khác

assert INDEX_PATH.exists(), f"Không tìm thấy FAISS index: {INDEX_PATH}"
assert META_PATH.exists(),  f"Không tìm thấy metadata: {META_PATH}"
assert JSONL_PATH.exists(), f"Không tìm thấy JSONL: {JSONL_PATH}"
assert MODEL_PATH.exists(), f"Không tìm thấy GGUF: {MODEL_PATH}"

print("✅ Paths OK, bắt đầu load FAISS & metadata...")

# ==========================
# 1. LOAD FAISS + METADATA
# ==========================

index = faiss.read_index(str(INDEX_PATH))
VEC_DIM = index.d
print(f"✅ Loaded FAISS index with dim = {VEC_DIM}")

meta: List[Dict[str, Any]] = []
with META_PATH.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        try:
            md = json.loads(line)
            if "chunk" not in md and "chunk_id" not in md:
                md["chunk"] = i
            meta.append(md)
        except Exception as e:
            print(f"[META WARN] line {i}: {e}")

print("✅ Loaded metadata rows:", len(meta))

records: List[Dict[str, Any]] = []
with JSONL_PATH.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        try:
            obj = json.loads(line)
            records.append(obj)
        except Exception as e:
            print(f"[JSONL WARN] line {i}: {e}")

print("✅ Loaded JSONL records:", len(records))


# ==========================
# 2. EMBEDDING MODEL (QUERY)
# ==========================

if VEC_DIM == 384:
    EMB_MODEL = "intfloat/multilingual-e5-small"
elif VEC_DIM == 768:
    EMB_MODEL = "intfloat/e5-base-v2"
else:
    EMB_MODEL = "intfloat/multilingual-e5-small"

print(f"✅ Using embedding model: {EMB_MODEL}")
embedder = SentenceTransformer(EMB_MODEL)


def embed_query(text: str) -> np.ndarray:
    q = "query: " + text
    vec = embedder.encode([q], normalize_embeddings=True).astype("float32")
    return vec  # (1, D)


# ==========================
# 3. NGÔN NGỮ (VI / EN)
# ==========================

VI_DIACRITIC_PATTERN = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵ"
    r"èéẹẻẽêềếệểễ"
    r"ìíịỉĩ"
    r"òóọỏõôồốộổỗơờớợởỡ"
    r"ùúụủũưừứựửữ"
    r"ỳýỵỷỹ"
    r"đ]"
)


def detect_lang(text: str) -> str:
    if VI_DIACRITIC_PATTERN.search(text.lower()):
        return "vi"
    return "en"


# ==========================
# 4. LOAD LLM (llama.cpp)
# ==========================

print(f"✅ Loading LLM from: {MODEL_PATH}")

try:
    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=4096,
        n_gpu_layers=16,  # chỉnh theo GPU
        seed=42,
        verbose=False,
    )
    print("✅ LLM loaded ok.")
except Exception as e:
    print("[⚠] LLM load failed, dùng Dummy model tạm:", e)

    class Dummy:
        def create_chat_completion(self, **kw):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "[Dummy LLM] Model not available, "
                                "this is a simple summary from context."
                            )
                        }
                    }
                ]
            }

    llm = Dummy()


# ==========================
# 5. RETRIEVAL
# ==========================

def search_docs(query: str, topk: int = 8) -> List[Dict[str, Any]]:
    vec = embed_query(query)
    D, I = index.search(vec, topk)
    hits: List[Dict[str, Any]] = []

    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(records):
            continue

        rec = records[idx]
        text = (
            rec.get("page_content")
            or rec.get("text")
            or rec.get("content")
            or ""
        )

        md = meta[idx] if idx < len(meta) else {}

        file = md.get("file") or md.get("path") or "unknown"
        section = md.get("section", "General")
        chunk = md.get("chunk", md.get("chunk_id", idx))
        lang = md.get("language", "en")

        snippet = str(text).replace("passage:", "", 1).strip()[:500]

        hits.append(
            {
                "score": float(score),
                "file": file,
                "section": section,
                "chunk": int(chunk),
                "snippet": snippet,
                "language": lang,
            }
        )

    return hits


def build_context(hits: List[Dict[str, Any]], max_chars: int = 1600) -> str:
    ctx_parts: List[str] = []
    total = 0
    for h in hits:
        tag = f"[{h['file']}#{h['chunk']}] "
        piece = tag + h["snippet"]
        if total + len(piece) > max_chars:
            break
        ctx_parts.append(piece)
        total += len(piece)
    return "\n\n".join(ctx_parts)


# ==========================
# 6. CONFIDENCE
# ==========================

def compute_confidence(hits: List[Dict[str, Any]], lang: str = "en") -> str:
    if not hits:
        return (
            "Độ tin cậy: Thấp (không tìm thấy đoạn văn liên quan)"
            if lang == "vi"
            else "Confidence: Low (no retrieved evidence)"
        )

    scores = [h["score"] for h in hits[:5]]
    avg = sum(scores) / len(scores)

    if avg >= 0.85:
        label_vi, label_en = "Cao", "High"
    elif avg >= 0.75:
        label_vi, label_en = "Trung bình", "Medium"
    else:
        label_vi, label_en = "Thấp", "Low"

    if lang == "vi":
        return f"Độ tin cậy: {label_vi} ({avg:.3f})"
    return f"Confidence: {label_en} ({avg:.3f})"


# ==========================
# 7. LLM ANSWER + RAG CHAT
# ==========================

def llm_answer(question: str, history: List[Tuple[str, str]], hits: List[Dict[str, Any]]) -> str:
    ctx = build_context(hits)
    user_lang = detect_lang(question)

    conv = ""
    for u, b in history[-4:]:
        conv += f"User: {u}\nAssistant: {b}\n"

    if user_lang == "vi":
        system_prompt = (
            "Bạn là một trợ lý y khoa cẩn trọng, chuyên về u não. "
            "Chỉ được phép sử dụng thông tin từ phần ngữ cảnh (context) cung cấp bên dưới. "
            "Nếu ngữ cảnh không đủ, hãy nói rằng bạn không chắc chắn và khuyến nghị người dùng nên gặp bác sĩ. "
            "Luôn trả lời bằng TIẾNG VIỆT.\n"
            "Khi người dùng hỏi về định nghĩa, nguyên nhân, triệu chứng, chẩn đoán hoặc sự khác nhau giữa các loại u, "
            "hãy trả lời chi tiết trong 1–2 đoạn văn (khoảng 6–10 câu), có thể dùng gạch đầu dòng.\n"
            "Ưu tiên trình bày: (1) định nghĩa, (2) nguồn gốc tế bào, (3) mức độ lành/ác tính và tốc độ phát triển, "
            "(4) vị trí thường gặp, (5) triệu chứng chính, (6) hướng điều trị tổng quát, "
            "(7) câu nhắc nhở không tự chẩn đoán."
        )
    else:
        system_prompt = (
            "You are a careful medical assistant specialized in brain tumors. "
            "Use ONLY the information from the provided context. "
            "If the context is insufficient, say you are not sure and suggest seeing a doctor. "
            "Always answer in ENGLISH.\n"
            "When the user asks about definitions, causes, symptoms, diagnosis, or the difference between tumor types, "
            "give a detailed explanation in 1–2 paragraphs (around 6–10 sentences) and optionally use short bullet points.\n"
            "Prefer the following structure: (1) definition, (2) cell of origin, (3) benign/malignant behavior and growth rate, "
            "(4) common locations, (5) key symptoms, (6) general management options, "
            "(7) a short safety note not to self-diagnose."
        )

    user_prompt = f"""
Conversation so far:
{conv}

New question:
{question}

Context from knowledge base:
{ctx}

Now answer the user's new question based ONLY on the context above.
""".strip()

    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.25,
        top_p=0.9,
        repeat_penalty=1.05,
        max_tokens=300,
    )

    ans = out["choices"][0]["message"]["content"].strip()
    conf = compute_confidence(hits, lang=user_lang)
    return ans + "\n\n" + conf


def rag_chat(message: str, history: List[Tuple[str, str]]) -> str:
    hits = search_docs(message, topk=8)
    if not hits:
        lang = detect_lang(message)
        if lang == "vi":
            return "Mình không tìm thấy thông tin phù hợp về câu hỏi này trong kho tài liệu về u não."
        else:
            return "I couldn't find relevant information about this question in the brain-tumor corpus."
    return llm_answer(message, history or [], hits)


# ==========================
# 8. FASTAPI APP + HTML
# ==========================

class ChatTurn(BaseModel):
    user: str
    bot: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatTurn] = []


class ChatResponse(BaseModel):
    answer: str
    history: List[ChatTurn]


app = FastAPI(title="Brain Tumor RAG Chatbot")

# Serve static files (HTML/CSS/JS) từ folder "public"
STATIC_DIR = Path(__file__).parent / "public"
STATIC_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=FileResponse)
def root():
    # Trả về file index.html trong folder public
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    history_pairs = [(h.user, h.bot) for h in req.history]
    answer = rag_chat(req.message, history_pairs)
    new_history = req.history + [ChatTurn(user=req.message, bot=answer)]
    return ChatResponse(answer=answer, history=new_history)


# Cho phép chạy trực tiếp: py app_brain_rag.py
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("final:app", host="0.0.0.0", port=8000, reload=True)