# build_index.py
# Tạo 3 file: brain_docs.jsonl, meta_index.jsonl, brain_docs.faiss
# dựa trên các tài liệu trong raw_docs / uploads

from pathlib import Path
import json
import re

import numpy as np
import faiss
import pdfplumber
import docx
from sentence_transformers import SentenceTransformer


# =========================
# PATH CONFIG
# =========================
BASE = Path(r"D:/Brain-Tumor-Classification-and-segmentation-main/medchat/data")

RAW_DIRS = [
    BASE / "raw_docs",
    BASE / "uploads",      # có gì thì dùng luôn, không có cũng không sao
]

OUT_DIR = BASE / "processed"
OUT_DIR.mkdir(exist_ok=True)

BRAIN_DOCS_JSONL = OUT_DIR / "brain_docs.jsonl"
META_JSONL       = OUT_DIR / "meta_index.jsonl"
FAISS_INDEX_FP   = OUT_DIR / "brain_docs.faiss"

# =========================
# THAM SỐ CHUNK
# =========================
CHUNK_SIZE = 350        # số từ mỗi chunk
CHUNK_OVERLAP = 50      # overlap giữa các chunk

# =========================
# MODEL EMBEDDING (E5)
# =========================
EMB_MODEL = "intfloat/multilingual-e5-small"
embedder = SentenceTransformer(EMB_MODEL)


# =========================
# HÀM ĐỌC FILE
# =========================
def _clean_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def read_pdf(path: Path) -> str:
    out = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            out.append(txt)
    return "\n".join(out)


def read_docx(path: Path) -> str:
    doc = docx.Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    if ext in [".txt", ".md"]:
        return read_txt(path)
    # các loại khác bỏ qua
    return ""


# =========================
# CHUNKING
# =========================
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        part = " ".join(words[i:i + size])
        if part.strip():
            chunks.append(part)
        i += max(1, size - overlap)
    return chunks


def detect_lang_simple(text: str) -> str:
    # tiếng Việt có dấu => 'vi', otherwise 'en'
    if re.search(r"[àáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹđ]", text.lower()):
        return "vi"
    return "en"


# =========================
# 1. ETL: ĐỌC & CHUNK
# =========================
all_chunks = []
all_meta   = []

print("🧠 Đang đọc tài liệu & chunk...")

for rd in RAW_DIRS:
    if not rd.exists():
        continue
    print(f"- Quét thư mục: {rd}")
    for p in rd.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in [".pdf", ".docx", ".txt", ".md"]:
            continue

        print(f"  + {p.name}")
        try:
            txt = extract_text(p)
        except Exception as e:
            print(f"    [WARN] Lỗi đọc file {p}: {e}")
            continue

        txt = _clean_text(txt)
        if len(txt) < 50:
            continue

        chunks = chunk_text(txt)
        lang = detect_lang_simple(txt[:2000])

        for i, ck in enumerate(chunks):
            all_chunks.append(ck)
            all_meta.append({
                "file": p.name,
                "path": str(p.relative_to(BASE)),
                "chunk": i,
                "language": lang,
                "topic": "brain_tumor",
            })

print(f"Tổng số chunk: {len(all_chunks)}")

if not all_chunks:
    raise SystemExit("❌ Không tìm được chunk nào. Kiểm tra lại thư mục raw_docs / uploads.")


# =========================
# 2. EMBEDDING
# =========================
print("🔎 Đang embed bằng", EMB_MODEL)
embs = embedder.encode(
    all_chunks,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True,
)

embs = np.asarray(embs, dtype="float32")
N, D = embs.shape
print("Embeddings shape:", embs.shape)


# =========================
# 3. XÂY DỰNG FAISS INDEX
# =========================
print("⚡ Xây FAISS index (cosine IP)...")
index = faiss.IndexFlatIP(D)
index.add(embs)
faiss.write_index(index, str(FAISS_INDEX_FP))


# =========================
# 4. LƯU JSONL
# =========================
print("💾 Lưu brain_docs.jsonl & meta_index.jsonl...")

with open(BRAIN_DOCS_JSONL, "w", encoding="utf-8") as f_txt, \
     open(META_JSONL, "w", encoding="utf-8") as f_meta:

    for ck, md in zip(all_chunks, all_meta):
        f_txt.write(json.dumps({"page_content": ck}, ensure_ascii=False) + "\n")
        f_meta.write(json.dumps(md, ensure_ascii=False) + "\n")

print("✅ DONE!")
print("  ->", FAISS_INDEX_FP)
print("  ->", BRAIN_DOCS_JSONL)
print("  ->", META_JSONL)