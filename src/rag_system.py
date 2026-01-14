"""
نظام RAG الطبي المحسّن - النسخة الاحترافية المستقرة
- Hybrid Search (Vector + BM25)
- E5 Protocol
- Medical Query Correction
"""

import sys
import logging
import subprocess
import time
import gc
from pathlib import Path
from typing import List, Dict

import torch
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

# =========================================================
# Load Config
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.config import (
    COLLECTION_NAME, CHROMADB_PATH, EMBEDDING_MODEL,
    LLM_CONFIG, RERANKER_CONFIG, HYBRID_SEARCH_CONFIG, SYSTEM_PROMPT
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MedicalRAG")

from src.hybrid_search import HybridSearchEngine


class MedicalRAGSystemImproved:

    def __init__(self):
        logger.info(f"🚀 تشغيل نظام RAG الطبي | Collection: {COLLECTION_NAME}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL, device=self.device
        )

        self.reranker = (
            CrossEncoder(RERANKER_CONFIG["model_name"], device=self.device)
            if RERANKER_CONFIG["enabled"] else None
        )

        self.client = chromadb.PersistentClient(path=str(CHROMADB_PATH))
        self.collection = self.client.get_collection(COLLECTION_NAME)

        self._initialize_bm25()

    # =========================================================
    # BM25 Initialization
    # =========================================================
    def _initialize_bm25(self):
        logger.info("⏳ تهيئة BM25...")
        data = self.collection.get(include=["documents"])
        self.documents = data.get("documents", [])

        self.hybrid_engine = (
            HybridSearchEngine(self.documents)
            if HYBRID_SEARCH_CONFIG.get("enabled", True)
            else None
        )

    # =========================================================
    # Safe Medical Query Correction (NO LOOP)
    # =========================================================
    def rewrite_query(self, question: str) -> str:
        """
        تصحيح السؤال إملائياً فقط (بدون توليد طبي)
        """
        prompt = (
            "صحح الأخطاء الإملائية في السؤال الطبي التالي "
            "وأعد كتابته بالعربية الفصحى فقط بدون أي شرح:\n"
            f"{question}"
        )

        try:
            corrected = self._call_llm(prompt)
            corrected = corrected.split("\n")[0].strip()
            return corrected if len(corrected) > 3 else question
        except:
            return question

    # =========================================================
    # Hybrid Retrieval (Vector + BM25)
    # =========================================================
    def retrieve_chunks_hybrid(self, query: str, top_k: int = 15) -> List[Dict]:
        if not self.collection:
            return []

        e5_query = f"query: {query}"

        query_emb = self.embedding_model.encode(
            e5_query, normalize_embeddings=True
        ).tolist()

        v_results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k * 2
        )

        vector_chunks = [
            {
                "content": d,
                "metadata": m,
                "id": i
            }
            for d, m, i in zip(
                v_results["documents"][0],
                v_results["metadatas"][0],
                v_results["ids"][0]
            )
        ]

        if self.hybrid_engine:
            return self.hybrid_engine.hybrid_search(
                query=query,
                vector_results=vector_chunks,
                documents=self.documents,
                top_k_final=top_k,
                vector_weight=HYBRID_SEARCH_CONFIG["vector_weight"],
                bm25_weight=HYBRID_SEARCH_CONFIG["bm25_weight"]
            )

        return vector_chunks[:top_k]

    # =========================================================
    # Reranking
    # =========================================================
    def rerank_chunks(self, query: str, chunks: List[Dict]) -> List[Dict]:
        if not self.reranker or not chunks:
            return chunks[:5]

        scores = self.reranker.predict(
            [[query, c["content"]] for c in chunks]
        )

        for c, s in zip(chunks, scores):
            c["rerank_score"] = float(s)

        chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
        return chunks[:5]

    # =========================================================
    # LLM Call
    # =========================================================
    def _call_llm(self, prompt: str) -> str:
        process = subprocess.Popen(
            ["ollama", "run", LLM_CONFIG["model_name"]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8"
        )
        stdout, _ = process.communicate(prompt, timeout=120)
        return stdout.strip()

    # =========================================================
    # Answer Generation
    # =========================================================
    def generate_answer(self, query: str, chunks: List[Dict]) -> str:
        context = "\n".join(
            [f"[{i+1}] {c['content']}" for i, c in enumerate(chunks)]
        )

        prompt = SYSTEM_PROMPT.format(
            context=context,
            question=query
        )

        return self._call_llm(prompt)

    # =========================================================
    # Main Pipeline
    # =========================================================
    def query(self, question: str, use_hybrid: bool = True):
        start = time.time()

        corrected_q = self.rewrite_query(question)
        logger.info(f"📝 {question} → {corrected_q}")

        chunks = (
            self.retrieve_chunks_hybrid(corrected_q)
            if use_hybrid else []
        )

        reranked = self.rerank_chunks(corrected_q, chunks)
        answer = self.generate_answer(corrected_q, reranked)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "answer": answer,
            "corrected_question": corrected_q,
            "sources": reranked,
            "time": round(time.time() - start, 2)
        }
