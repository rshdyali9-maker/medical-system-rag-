"""
نظام البحث الهجين (Hybrid Search Engine)
يجمع بين:
- البحث الدلالي (Vector Search)
- البحث النصي (BM25)
مع معالجة متقدمة ومرنة للغة العربية
"""

import logging
import re
from typing import List, Dict, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class HybridSearchEngine:
    def __init__(self, documents: List[str] = None):
        self.documents = documents or []
        self.bm25_index = None

        if self.documents:
            self._build_bm25_index(self.documents)

    # =========================================================
    # Arabic Tokenization (Advanced + Fuzzy Normalization)
    # =========================================================
    def _tokenize(self, text: str) -> List[str]:
        """
        تقسيم النص العربي مع:
        - إزالة التشكيل
        - توحيد الحروف
        - معالجة الأخطاء الإملائية الشائعة
        - تحسين المطابقة في BM25
        """
        if not text:
            return []

        # إزالة التشكيل
        text = re.sub(r"[\u064B-\u0652]", "", text)

        # تحويل إلى lowercase
        text = text.lower()

        # توحيد الحروف العربية (Fuzzy Normalization)
        text = re.sub(r"[أإآ]", "ا", text)
        text = text.replace("ة", "ه")
        text = text.replace("ى", "ي")

        # إزالة الرموز
        text = re.sub(r"[^\w\s]", " ", text)

        return text.split()

    # =========================================================
    # BM25 Index Builder
    # =========================================================
    def _build_bm25_index(self, documents: List[str]) -> None:
        try:
            tokenized_docs = [self._tokenize(doc) for doc in documents]
            self.bm25_index = BM25Okapi(tokenized_docs)
            logger.info(f"✓ تم بناء فهرس BM25 من {len(documents):,} مستند")
        except Exception as e:
            logger.error(f"❌ خطأ في بناء فهرس BM25: {e}")
            raise

    # =========================================================
    # BM25 Search
    # =========================================================
    def bm25_search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        if self.bm25_index is None:
            return []

        try:
            query_tokens = self._tokenize(query)
            scores = self.bm25_index.get_scores(query_tokens)

            ranked_indices = np.argsort(scores)[::-1][:top_k]
            return [(idx, scores[idx]) for idx in ranked_indices if scores[idx] > 0]

        except Exception as e:
            logger.error(f"❌ خطأ في البحث BM25: {e}")
            return []

    # =========================================================
    # Reciprocal Rank Fusion (RRF)
    # =========================================================
    def reciprocal_rank_fusion(
        self,
        vector_results: List[Dict],
        bm25_results: List[Tuple[int, float]],
        vector_weight: float = 0.8,
        bm25_weight: float = 0.2,
        k: int = 60
    ) -> List[Dict]:
        """
        دمج نتائج البحث المتجهي و BM25 مع ضمان عدم فقدان أي نتيجة
        """
        rrf_scores: Dict[str, float] = {}
        content_to_meta: Dict[str, Dict] = {}

        # نتائج Vector Search
        for rank, res in enumerate(vector_results, start=1):
            content = res["content"]
            score = vector_weight * (1 / (k + rank))

            rrf_scores[content] = score
            content_to_meta[content] = res.get("metadata", {})

        # نتائج BM25
        for rank, (idx, _) in enumerate(bm25_results, start=1):
            content = self.documents[idx]
            score = bm25_weight * (1 / (k + rank))

            if content in rrf_scores:
                rrf_scores[content] += score
            else:
                rrf_scores[content] = score
                content_to_meta[content] = {"source": "bm25_fallback"}

        # ترتيب النتائج النهائية
        final_results = []
        for content, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            final_results.append({
                "content": content,
                "metadata": content_to_meta.get(content, {}),
                "hybrid_score": score
            })

        return final_results

    # =========================================================
    # Hybrid Search Pipeline
    # =========================================================
    def hybrid_search(
        self,
        query: str,
        vector_results: List[Dict],
        documents: List[str],
        top_k_final: int = 10,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3
    ) -> List[Dict]:

        try:
            # بناء الفهرس إذا لم يكن موجودًا
            if not self.documents and documents:
                self.documents = documents
                self._build_bm25_index(documents)

            bm25_res = self.bm25_search(query, top_k=20)

            fused_results = self.reciprocal_rank_fusion(
                vector_results=vector_results,
                bm25_results=bm25_res,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight
            )

            return fused_results[:top_k_final]

        except Exception as e:
            logger.error(f"❌ خطأ في البحث الهجين: {e}")
            return vector_results[:top_k_final]
