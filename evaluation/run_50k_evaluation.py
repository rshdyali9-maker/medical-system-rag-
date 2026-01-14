import sys
import time
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

# إعداد المسارات
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.rag_system import MedicalRAGSystemImproved
from evaluation.rag_evaluation_system import RAGEvaluationSystem

def main():
    # 1. تهيئة النظام والتقييم
    print("🚀 جاري تهيئة نظام الـ RAG وتحميل الفهارس (700K Docs)...")
    rag = MedicalRAGSystemImproved()
    evaluator = RAGEvaluationSystem(rag)
    
    # 2. قراءة ملف البيانات
    excel_path = PROJECT_ROOT / "data" / "AHD.xlsx"
    print(f"📅 جاري قراءة عينات الاختبار من: {excel_path.name}")
    
    # القفز عن أول 700 ألف سجل وقراءة 100 عينة
    test_df = pd.read_excel(excel_path, skiprows=range(1, 700001), nrows=100)
    
    # 🔥 التعديل الجوهري: توحيد أسماء الأعمدة لتجنب KeyError
    # سيقوم بتحويل 'Question' إلى 'question' و 'Answer' إلى 'answer'
    test_df.columns = [str(col).strip().lower() for col in test_df.columns]
    
    print(f"✅ تم تحميل {len(test_df)} عينة. بدء عملية التقييم...")
    print("-" * 50)

    all_results = []
    
    # 3. حلقة المعالجة
    for idx, row in test_df.iterrows():
        try:
            # استخراج السؤال والجواب المرجعي
            q = row['question']
            a = row['answer']
            
            # تخطي السجلات الفارغة إن وجدت
            if pd.isna(q) or str(q).strip() == "":
                continue

            current_id = idx + 700001
            start_t = time.time()
            
            # أ) استرجاع المستندات (Hybrid Retrieval)
            chunks = rag.retrieve_chunks_hybrid(q)
            
            # ب) توليد الإجابة من الـ LLM
            res = rag.query(q)
            
            duration = time.time() - start_t

            # ج) حساب المقاييس (Similarity, ROUGE, BLEU, etc.)
            metrics = evaluator.calculate_metrics(q, res["answer"], a, chunks, duration)
            
            all_results.append({
                "id": current_id, 
                "question": q, 
                "reference_answer": a,
                "generated_answer": res["answer"],
                "metrics": metrics
            })
            
            print(f"✅ تم معالجة السجل {current_id} | الزمن: {duration:.2f} ثانية")

        except Exception as e:
            print(f"❌ خطأ في السجل {idx + 700001}: {str(e)}")
            continue

    # 4. حفظ النتائج
    output_folder = PROJECT_ROOT / "evaluation" / "blind_test_results"
    output_folder.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = output_folder / f"eval_results_{timestamp}.json"
    
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({"results": all_results}, f, ensure_ascii=False, indent=2)

    print("-" * 50)
    print(f"✨ اكتمل التقييم! تم حفظ النتائج في: {save_path}")

if __name__ == "__main__":
    main()