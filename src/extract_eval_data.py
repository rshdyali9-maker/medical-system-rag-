import pandas as pd
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# تعديل القيم الافتراضية لتناسب طلبك الحالي
def extract_evaluation_samples(input_file, output_file, start_index=700000, sample_size=100):
    print(f"Reading data from {input_file} starting from row {start_index + 1}...")
    
    try:
        # skiprows يتخطى الأسطر، ونحن نريد البدء من السجل 700,001
        df = pd.read_excel(input_file, skiprows=range(1, start_index + 1), nrows=sample_size)
        
        # التأكد من أسماء الأعمدة (Question, Answer)
        print(f"Extracted {len(df)} samples.")
        
        # حفظ كـ Excel للتوثيق
        df.to_excel(output_file, index=False)
        
        # حفظ كـ JSON لسهولة استخدامه في كود التقييم (run_50k_evaluation.py)
        json_output = str(output_file).replace('.xlsx', '.json')
        df.to_json(json_output, orient='records', force_ascii=False, indent=4)
        
        print(f"✅ Saved files to:\n1. {output_file}\n2. {json_output}")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    input_path = PROJECT_ROOT / 'data' / 'AHD.xlsx'
    # تغيير اسم المخرج ليكون واضحاً أنه اختبار الـ 100 سجل
    output_path = PROJECT_ROOT / 'data' / 'blind_test_samples_100.xlsx'
    
    if not os.path.exists(input_path):
        print(f"Error: Input file {input_path} not found.")
    else:
        extract_evaluation_samples(input_path, output_path)