import json
import time
import numpy as np
import pandas as pd
from typing import Dict
from sentence_transformers import util
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

class RAGEvaluationSystem:
    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        self.smoothie = SmoothingFunction().method4

    def calculate_metrics(self, question, gen_ans, exp_ans, retrieved_docs, process_time) -> Dict:
        # 1. Semantic Similarity
        emb1 = self.rag_system.embedding_model.encode(gen_ans, convert_to_tensor=True)
        emb2 = self.rag_system.embedding_model.encode(exp_ans, convert_to_tensor=True)
        semantic_sim = util.pytorch_cos_sim(emb1, emb2).item()

        # 2. ROUGE & 3. BLEU
        rouge = self.rouge_scorer.score(exp_ans, gen_ans)
        bleu = sentence_bleu([exp_ans.split()], gen_ans.split(), smoothing_function=self.smoothie)

        # 4. Precision, 5. Recall, 6. MRR (Retrieval Evaluation)
        # نعتبر المستند ذا صلة إذا احتوى على جزء من الإجابة المرجعية
        hits = [1 if exp_ans[:50].lower() in doc.get('content', '').lower() else 0 for doc in retrieved_docs]
        
        precision = sum(hits) / len(hits) if hits else 0
        recall = 1 if sum(hits) > 0 else 0
        mrr = 0
        for i, hit in enumerate(hits):
            if hit:
                mrr = 1 / (i + 1)
                break

        # 7. Success Rate (0.7 Threshold)
        success = 1 if semantic_sim > 0.7 else 0

        # 8. Length Ratio
        len_ratio = len(gen_ans) / len(exp_ans) if len(exp_ans) > 0 else 0

        return {
            "semantic_similarity": float(semantic_sim),
            "rouge1": float(rouge["rouge1"].fmeasure),
            "bleu": float(bleu),
            "precision": float(precision),
            "recall": float(recall),
            "mrr": float(mrr),
            "success": int(success),
            "time": float(process_time),
            "length_ratio": float(len_ratio)
        }