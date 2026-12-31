# ============================================================
# 我的项目 · 第 1 步：把 notes.md 建成向量库
# 目标：跑通后 chroma_db/ 里就躺着你的 472 行踩坑笔记
# 注意：这个文件只跑一次！每跑一次就往库里塞一份（这里没做 md5 去重）
# ============================================================

# 提示：翻 P4_RAG项目案例/vector_stores.py 和 knowledge_base.py 的 import 区
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 你的笔记（这是我陪你写的、你亲手踩的坑）
NOTES = r"C:\Users\王滔\Desktop\python-learning\notes.md"
DB = r"C:\dev\AI-RAG-Agent\P6_我的项目_Python踩坑助手\chroma_db"

# ② 读文件
with open(NOTES, encoding="utf-8") as f:
    text = f.read()

# ③ 切块：1000 字一块，块与块重叠 100 字（防止一句话被切断在两块之间）
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_text(text)

# ④ 存进向量库
db = Chroma.from_texts(
    texts=chunks,
    embedding=DashScopeEmbeddings(model="text-embedding-v4"),
    persist_directory=DB,
)

print(f"入库完成，共 {len(chunks)} 块")
