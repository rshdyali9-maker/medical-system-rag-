import chromadb
from pathlib import Path

# إعداد المسارات (تأكد أنها نفس المسارات المستخدمة في البناء)
DATA_DIR = Path("data")
db_path = str(DATA_DIR / "chromadb")

# الاتصال بالقاعدة
client = chromadb.PersistentClient(path=db_path)

# الحصول على قائمة بكل المجموعات المتاحة
collections = client.list_collections()

print("\n" + "="*50)
print("📂 المجموعات المكتشفة في قاعدة البيانات:")
for col in collections:
    print(f"- {col.name}")
print("="*50)

if collections:
    # فحص أول مجموعة موجودة تلقائياً
    col_name = collections[0].name
    collection = client.get_collection(name=col_name)
    print(f"\n📊 فحص المجموعة: [{col_name}]")
    print(f"• إجمالي السجلات: {collection.count():,}")
else:
    print("\n❌ لم يتم العثور على أي مجموعات! تأكد من مسار المجلد.")