# ============================================================
# 我的项目 · 第 2 步：把向量库接成 Agent 的工具
# 目标：问一个 Python 报错，Agent 自己去你的笔记里查，再回答
# 零件全是你在 04_最小Agent骨架默写里敲过的，只多了「查库」这个工具
# ============================================================

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.tools import tool

DB = r"C:\dev\AI-RAG-Agent\P6_我的项目_Python踩坑助手\chroma_db"

# ① 把「查库」包成一个工具
# 提示：tools 的三个要件——@装饰器(description=...)、函数签名 (query: str) -> str、返回字符串
@tool(description="从王滔的Python踩坑笔记中检索相关内容")
def search_notes(query: str) -> str:
    db = Chroma(
        persist_directory=DB,
        embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
    )
    docs = db.similarity_search_with_score(query, k=5)

    if not docs:
        return "NO_MATCH"

    best_doc, best_score = docs[0]

    if best_score > 1.0:
        return "NO_MATCH"

    result = ""
    for doc, score in docs:
        if score <= 1.0:
            result += doc.page_content + "\n\n"

    return result

# ② 组装 Agent（04 默写过，三样东西）
model = ChatTongyi(model="qwen-max")

system_prompt = """
    你是王滔的 Python 踩坑助手。
    
    请严格根据提供的笔记内容回答用户问题。
    如果笔记内容无法回答问题，请回答“笔记里没有相关内容”。
    禁止补充笔记之外的知识。
    
    请按照以下格式回答：
    
    原因：说明问题为什么出现。
    解决：说明应该如何处理。
"""

# ③ 跑：问一个只有你笔记里才有的报错
if __name__ == "__main__":
    while True:
        q = input("User: ")
        if q == "q":
            break

        search_result = search_notes.invoke(q)

        if search_result == "NO_MATCH":
            print("笔记里没有相关内容")
            continue

        prompt = f"""
        用户问题：
        {q}

        检索到的笔记：
        {search_result}
        """

        response = model.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])

        print(response.content)




