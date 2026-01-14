import sys
import os
from datetime import datetime
from pathlib import Path

# =============================
# إعداد المسارات (لضمان العثور على src و config)
# =============================
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import streamlit as st

# =============================
# استيراد نظام RAG والإعدادات مع معالجة الأسماء
# =============================
try:
    # تعديل الاستيراد ليتوافق مع الكود المطور
    from src.rag_system import MedicalRAGSystemImproved as MedicalRAGSystem
    from config.config import INTERFACE_CONFIG
except ImportError:
    try:
        from rag_system import MedicalRAGSystemImproved as MedicalRAGSystem
        from config.config import INTERFACE_CONFIG
    except ImportError as e:
        st.error(f"❌ تعذر العثور على ملفات النظام الأساسية: {e}")
        st.stop()

# =============================
# إعداد صفحة Streamlit
# =============================
st.set_page_config(
    page_title=INTERFACE_CONFIG.get("title", "المساعد الطبي الذكي"),
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================
# CSS لدعم العربية (RTL) وتحسين المظهر
# =============================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&display=swap');
    
    html, body, [class*="css"], .stMarkdown {
        direction: rtl;
        text-align: right;
        font-family: 'Cairo', sans-serif;
    }
    .answer-box {
        background-color: #f0f7ff;
        padding: 20px;
        border-radius: 10px;
        border-right: 5px solid #0066cc;
        margin-top: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .source-box {
        background-color: #fafafa;
        padding: 12px;
        border-radius: 8px;
        border-right: 4px solid #28a745;
        margin-bottom: 10px;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 8px;
        border-right: 5px solid #ffc107;
        margin: 15px 0;
    }
    .chunk-content {
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 5px;
        margin-top: 8px;
        font-size: 0.9em;
        border-right: 2px solid #6c757d;
    }
</style>
""", unsafe_allow_html=True)

# =============================
# تحميل نظام RAG (مرة واحدة فقط لضمان السرعة)
# =============================
@st.cache_resource(show_spinner=False)
def load_rag():
    return MedicalRAGSystem()

if "rag" not in st.session_state:
    with st.spinner("🔄 جاري تهيئة النظام الطبي المحسّن (تضمين + بحث هجين)..."):
        try:
            st.session_state.rag = load_rag()
        except Exception as e:
            st.error(f"❌ فشل تحميل نماذج الذكاء الاصطناعي: {e}")
            st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

# =============================
# واجهة المستخدم الرئيسية
# =============================
st.title("🏥 " + INTERFACE_CONFIG.get("title", "المساعد الطبي الذكي"))
st.markdown(f"**{INTERFACE_CONFIG.get('description', 'نظام دعم القرار الطبي القائم على البحث المستند للمراجع')}**")

st.markdown("""
<div class="warning-box">
⚠️ <strong>تنبيه طبي هام:</strong>
هذا النظام تجريبي ويعتمد على تقنية RAG لتقديم معلومات من مراجع طبية. 
<strong>لا تتخذ أي قرار طبي بناءً على هذه الإجابات دون استشارة طبيب متخصص.</strong>
</div>
""", unsafe_allow_html=True)

# =============================
# الشريط الجانبي (Sidebar)
# =============================
with st.sidebar:
    st.header("📊 حالة النظام")
    if "rag" in st.session_state and st.session_state.rag.collection:
        st.success("✅ قاعدة البيانات متصلة")
        try:
            count = st.session_state.rag.collection.count()
            st.metric("عدد الشرائح المرجعية", f"{count:,}")
        except: pass
    else:
        st.error("❌ قاعدة البيانات غير متوفرة")

    st.info("💡 **المرحلة 2:** تم تفعيل البحث الهجين (Hybrid Search) ونموذج التضمين e5-large.")
    
    st.divider()
    if st.button("🗑️ مسح سجل المحادثة"):
        st.session_state.history.clear()
        st.rerun()

# =============================
# منطقة إدخال السؤال
# =============================
with st.form("question_form", clear_on_submit=True):
    question = st.text_area(
        "🩺 ما هو استفسارك الطبي؟",
        height=100,
        placeholder="مثال: ما هي بروتوكولات علاج ضغط الدم المرتفع؟"
    )
    submit = st.form_submit_button("🔍 تحليل واسترجاع الإجابة")

# =============================
# معالجة السؤال وعرض النتائج
# =============================
if submit and question.strip():
    with st.spinner("🤖 جاري البحث في المراجع وتوليد الإجابة..."):
        try:
            # تشغيل الاستعلام
            result = st.session_state.rag.query(question.strip(), use_hybrid=True)

            # حفظ في السجل
            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M"),
                "question": question,
                "answer": result["answer"]
            })

            # عرض الإجابة الرئيسية
            st.markdown(f"""
            <div class="answer-box">
                <h3 style='margin-top:0;'>💬 الإجابة المستندة للمراجع:</h3>
                <div>{result["answer"]}</div>
            </div>
            """, unsafe_allow_html=True)

            # عرض إحصائيات المعالجة
            st.caption(f"⏱️ وقت المعالجة: {result.get('processing_time', 0):.2f} ثانية")

            # عرض المصادر
            if result.get("sources"):
                st.write("---")
                st.subheader("📚 المراجع الطبية التي اعتمدت عليها الإجابة")
                
                for i, doc in enumerate(result["sources"], 1):
                    meta = doc.get("metadata", {})
                    content = doc.get("content", "")
                    
                    st.markdown(f"""
                    <div class="source-box">
                        <strong>المصدر {i}:</strong> {meta.get('category', 'عام')} <br>
                        <small>درجة المطابقة: {doc.get('rerank_score', 'N/A')}</small>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    with st.expander(f"محتوى الشريحة رقم {i}"):
                        st.write(content)

        except Exception as e:
            st.error(f"❌ حدث خطأ أثناء المعالجة: {str(e)}")

# =============================
# سجل المحادثة
# =============================
if st.session_state.history:
    st.write("---")
    st.subheader("🕘 الأسئلة السابقة")
    for item in reversed(st.session_state.history[:-1]):
        with st.chat_message("user"):
            st.write(item['question'])
        with st.chat_message("assistant"):
            st.write(item['answer'])

st.divider()
st.caption("نظام RAG الطبي المطور - الإصدار 2.0")