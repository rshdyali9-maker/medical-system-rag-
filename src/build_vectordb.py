"""
بناء قاعدة البيانات الشعاعية (Vector Database) مع Chunking
تم تعديله ليكون ديناميكياً ويعمل على أي جهاز مع إضافة بادئة passage
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import time
from pathlib import Path
import sys
import ijson
import gc
import re
import os

# =============================================================
# تحميل الإعدادات
# =============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

try:
    from config.config import DATA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_DEVICE, MAX_DOCUMENTS, CHUNKING_CONFIG
except ImportError:
    print("❌ خطأ: لم يتم العثور على ملف التكوين config/config.py")
    sys.exit(1)

# =============================================================
# ثوابت التحكم
# =============================================================
BATCH_SIZE = 256          # دفعات المعالجة لـ ChromaDB
EMBED_BATCH_SIZE = 32     
CHUNK_SIZE = CHUNKING_CONFIG["chunk_size"]
CHUNK_OVERLAP = CHUNKING_CONFIG["chunk_overlap"]

# =============================================================
# دالة تقسيم النصوص إلى شرائح (Chunking)
# =============================================================
def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text: return []
    words = re.findall(r'\S+', text)
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
        if start >= len(words):
            break
    return chunks

# =============================================================
# بناء قاعدة البيانات
# =============================================================
def build_vector_database(documents_file: str, db_path: str, collection_name: str = COLLECTION_NAME, embedding_model_name: str = EMBEDDING_MODEL):
    print("=" * 70)
    print(f"🚀 بدء بناء قاعدة البيانات الشعاعية")
    print("=" * 70)

    if not os.path.exists(documents_file):
        print(f"❌ خطأ: ملف المستندات غير موجود في: {documents_file}")
        print("💡 يرجى تشغيل src/data_processing.py أولاً لإنشاء هذا الملف.")
        return None

    # تحديد الجهاز المستخدم
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # تحميل نموذج التضمين
    print(f"\n🤖 تحميل نموذج التضمين: {embedding_model_name} على {device}")
    embedding_model = SentenceTransformer(embedding_model_name, device=device)
    print("✓ تم تحميل النموذج بنجاح")

    # إنشاء ChromaDB
    print(f"\n💾 الاتصال بقاعدة البيانات في: {db_path}")
    client = chromadb.PersistentClient(
        path=db_path,
        settings=Settings(anonymized_telemetry=False, allow_reset=True)
    )

    # تنظيف المجموعة القديمة لضمان عدم حدوث تعارض
    try:
        client.delete_collection(name=collection_name)
        print(f"🗑️ تم حذف المجموعة القديمة '{collection_name}'")
    except:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"description": "قاعدة المعرفة الطبية العربية - نسخة محسنة"}
    )

    print(f"\n🔄 بدء معالجة الملف واستخراج الشرائح...")
    start_time = time.time()

    batch = []
    global_chunk_counter = 0  
    doc_counter = 0

    with open(documents_file, "r", encoding="utf-8") as f:
        for doc in ijson.items(f, "item"):
            doc_counter += 1
            content_chunks = chunk_text(doc.get("content", ""))
            
            for i, chunk in enumerate(content_chunks):
                unique_id = f"doc_{doc.get('id', doc_counter)}_ch{i}_idx{global_chunk_counter}"
                
                batch.append({
                    "id": unique_id,
                    "content": chunk,
                    "category": doc.get("category", "عام"),
                    "question": doc.get("question", "")[:300],
                    "answer": doc.get("answer", "")[:300],
                    "metadata": doc.get("metadata", {})
                })
                
                global_chunk_counter += 1

                if len(batch) >= BATCH_SIZE:
                    _process_batch(batch, collection, embedding_model)
                    print(f"✅ تم إدخال {global_chunk_counter:,} شريحة حتى الآن...")
                    batch.clear()
                    gc.collect()

            if global_chunk_counter >= MAX_DOCUMENTS:
                print(f"⚠️ تم الوصول للحد الأقصى المطلوب ({MAX_DOCUMENTS:,} شريحة)")
                break

    if batch:
        _process_batch(batch, collection, embedding_model)
        batch.clear()

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"✨ تم الانتهاء بنجاح!")
    print(f"• إجمالي الشرائح المخزنة: {collection.count():,}")
    print(f"• الزمن المستغرق: {elapsed/60:.2f} دقيقة")
    print("=" * 70)

    return collection

# =============================================================
def _process_batch(batch, collection, embedding_model):
    """معالجة وتضمين دفعة من البيانات مع إضافة بادئة passage"""
    ids = [item["id"] for item in batch]
    original_texts = [item["content"] for item in batch]
    
    # 💡 التعديل المطلوب: إضافة بادئة passage لكل نص قبل عملية الـ embedding
    texts_for_embedding = [f"passage: {text}" for text in original_texts]

    metadatas = [{
        "category": item["category"],
        "question": item["question"],
        "answer": item["answer"],
        "source_doc_id": item["id"].split('_')[1] 
    } for item in batch]

    # تحويل النصوص (مع البادئة) إلى متجهات
    embeddings = embedding_model.encode(
        texts_for_embedding,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True
    ).tolist()

    # الإضافة إلى ChromaDB (نخزن النص الأصلي بدون البادئة في documents للعرض لاحقاً)
    collection.add(
        ids=ids,
        documents=original_texts, 
        embeddings=embeddings,
        metadatas=metadatas
    )

    del ids, original_texts, texts_for_embedding, metadatas, embeddings

# =============================================================
if __name__ == "__main__":
    documents_file = DATA_DIR / "processed_documents.json"
    db_path = str(DATA_DIR / "chromadb")

    build_vector_database(
        documents_file=str(documents_file),
        db_path=db_path
    )