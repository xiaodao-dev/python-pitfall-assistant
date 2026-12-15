# ============================================================
# 我的项目 · 第 2 步：把向量库接成 Agent 的工具
# 目标：问一个 Python 报错，Agent 自己去你的笔记里查，再回答
# 零件全是你在 04_最小Agent骨架默写里敲过的，只多了「查库」这个工具
# ============================================================

from langchain_chroma import Chroma              # 空1：向量库类（和 01 文件一样）
from langchain_community.embeddings import DashScopeEmbeddings   # 空2：嵌入模型类（和 01 一样）
from langchain.agents import create_agent              # 空3：组装 Agent 的函数（04 默写过）
from langchain_community.chat_models.tongyi import ChatTongyi  # 空4：模型类（04 用过）
from langchain_core.tools import tool          # 空5：把函数变成工具的装饰器（04 用过）

DB = r"C:\dev\AI-RAG-Agent\P6_我的项目_Python踩坑助手\chroma_db"

# ① 把「查库」包成一个工具
# 提示：tools 的三个要件——@装饰器(description=...)、函数签名 (query: str) -> str、返回字符串
@tool(description="从王滔的Python踩坑笔记中检索相关内容")   # 空6：和空5一样
def search_notes(query: str) -> str:
    db = Chroma(
        persist_directory=DB,
        embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),  # 空7：和空2一样
    )
    docs = db.similarity_search_with_score(query, k=1)                  # 空8：相似度检索方法，k=3 取最像的3块
    # 把 3 块拼成一段字符串（拼接用 +=，你之前的老坑）
    result = ""
    for i, (question, keywords) in enumerate(docs, 1):
        if keywords > 1.0:
            return "笔记里没有相关内容"
        result += question.page_content + "\n\n"
        print("【检索到的东西】", docs[0])
    return result                                 # 必须返回字符串，工具才有输出

# ② 组装 Agent（04 默写过，三样东西）
agent = create_agent(                                   # 空9：和空3一样
    model=ChatTongyi(model="qwen-max"),               # 空10：和空4一样
    system_prompt="你是王滔的Python踩坑助手。只能依据检索到的笔记回答问题，笔记里没有就说不知道,禁止补充笔记外的任何内容，哪怕你觉得对。",
    tools=[search_notes],                               # 空11：把上面那个工具注册进来
)

# ③ 跑：问一个只有你笔记里才有的报错
if __name__ == "__main__":
    while True:
        q = input("User: ")
        if q == "q":
            break
        for chunk in agent.stream(
            {"messages": [{"role": "user", "content": q}]},
            stream_mode="values"
        ):
            print(chunk["messages"][-1].content, end="", flush=True)
