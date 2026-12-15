# ============================================================
# 我的项目 · 第 4 步：检索诊断 —— 看看"查库查错"到底长什么样
# 今天不上新功能，只做一件事：把召回的内容打出来，亲眼看看。
# 不看到召回结果，谈混合检索 / rerank 都是空谈。
# ============================================================

from langchain_chroma import Chroma                          # 空1：Chroma 从哪个包来？（抄 01/02/03）
from langchain_community.embeddings import DashScopeEmbeddings   # 空2：嵌入模型类名

DB = r"C:\dev\AI-RAG-Agent\P6_我的项目_Python踩坑助手\chroma_db"

db = Chroma(
    persist_directory=DB,
    embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),   # 空3：把空2的类实例化
)

# 同一个坑，两种问法
questions = [
    "import 之后 data1.json 每次都被重置",   # 评估集第5题原题（FAIL 的那道）
    "最上层",                                  # 空4：你自己换个问法——意思一样，字尽量不一样
]

for q in questions:
    print("=" * 60)
    print("问题:", q)
    docs = db.similarity_search(q, k=5)   # 把 k 从 3 改成 5                   # 空5：查库方法名
    for i, doc in enumerate(docs, 1):
        print(f"  召回{i}: {doc.page_content[:300]}")  # 空6：取正文的属性名

# ------------------------------------------------------------
# 观察题（跑完对着输出想，不用写代码）：
# 1. 两种问法召回的 3 块，内容/顺序一样吗？
# 2. 第5题的关键词 "顶层" "__main__" 在召回的块里出现了吗？
#    → 没出现，就该第5题 FAIL，病根在检索不在提示词。
# 3. 换问法后召回变了 → 说明检索结果受"问法"影响，这就是纯向量的软肋。
# ------------------------------------------------------------
