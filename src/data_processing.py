import pandas as pd
import json
import re
from tqdm import tqdm
from pathlib import Path
import sys

# استيراد التكوين
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.config import DATA_DIR

def clean_medical_text(text):
    """تنظيف متقدم للنصوص الطبية العربية"""
    if pd.isna(text):
        return ""
    text = str(text).strip()
    
    # 1. إزالة الروابط والإيميلات والرموز غير العربية (لتجنب خلط اللغات)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # السماح فقط بالعربية، الأرقام، وبعض علامات الترقيم الضرورية
    text = re.sub(r'[^\u0600-\u06FF0-9\s.,؟!]', '', text)
    
    # 2. إزالة العبارات الشخصية المتكررة التي تشتت الـ RAG
    noise_phrases = [
        "أبي مريض", "امي معها", "انا من العراق", "عندي مرض", 
        "لدي مرض", "حوالي سنة", "ساعدوني", "جزاكم الله"
    ]
    for phrase in noise_phrases:
        text = text.replace(phrase, "")

    # 3. تنظيف المسافات
    text = ' '.join(text.split())
    return text

def process_medical_data(input_file: Path = None, output_file: Path = None):
    print("=" * 70)
    print("🚀 معالجة البيانات الطبية المطورة (نسخة الدقة العالية)")
    print("=" * 70)
    
    if input_file is None:
        input_file = DATA_DIR / "AHD.xlsx"
    if output_file is None:
        output_file = DATA_DIR / "processed_documents.json"
    
    try:
        df = pd.read_excel(input_file, engine='openpyxl')
    except Exception as e:
        print(f"❌ خطأ في التحميل: {e}")
        return []

    # تنظيف أساسي
    df = df.dropna(subset=['Question', 'Answer']).drop_duplicates(subset=['Question', 'Answer'])
    
    # تطبيق التنظيف المطور
    print("\n🧹 جاري التنظيف العميق للنصوص وفلترة القصص الشخصية...")
    df['Question'] = df['Question'].apply(clean_medical_text)
    df['Answer'] = df['Answer'].apply(clean_medical_text)
    df['Category'] = df['Category'].fillna("عام").apply(clean_medical_text)
    
    # إزالة ما تبقى من نصوص قصيرة بعد التنظيف
    df = df[(df['Question'].str.len() >= 10) & (df['Answer'].str.len() >= 20)]

    documents = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="تجهيز مستندات RAG"):
        # ملاحظة مهندس: جعلنا الإجابة هي الجزء الأكبر في الـ content لزيادة دقة الـ Embedding
        document = {
            'id': f"doc_{idx}",
            'question': row['Question'],
            'answer': row['Answer'],
            'category': row['Category'],
            # تحسين الـ Content ليناسب نموذج E5 (مركز على الإجابة الطبية)
            'content': f"الموضوع: {row['Category']}. المعلومة الطبية: {row['Answer']}. السياق: {row['Question']}",
            'metadata': {
                'category': row['Category'],
                'type': 'medical_record',
                'id': idx
            }
        }
        documents.append(document)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ تم الحفظ! إجمالي المستندات النظيفة: {len(documents):,}")
    return documents

if __name__ == "__main__":
    process_medical_data()