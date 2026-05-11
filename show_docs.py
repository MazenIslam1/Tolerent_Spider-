import json

def show_new_documents():
    with open("data/documents.json", "r", encoding="utf-8") as f:
        docs = json.load(f)
    
    print("=== قائمة المقالات في قاعدة البيانات ===")
    for doc in docs:
        print(f"ID: {doc['id']:<3} | Title: {doc['title']}")

if __name__ == "__main__":
    show_new_documents()