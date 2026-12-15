# ============================================================
# 我的项目 · 第 3 步：评估集 —— 把"感觉答得不错"变成"8 题里几题对"
# 这步的重点不是写代码，是你来定「什么算答对」
# 下面 agent 部分照抄 02（你填过两遍了），空留在评估逻辑上
# ============================================================

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain.agents import create_agent
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.tools import tool

DB = r"C:\dev\AI-RAG-Agent\P6_我的项目_Python踩坑助手\chroma_db"

@tool(description="从王滔的Python踩坑笔记中检索相关内容")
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
    return result

agent = create_agent(
    model=ChatTongyi(model="qwen-max"),
    system_prompt="你是王滔的Python踩坑助手。只能依据检索到的笔记回答问题，笔记里没有就说不知道,禁止补充笔记外的任何内容，哪怕你觉得对。",
    tools=[search_notes],
)

# ------------------------------------------------------------
# 评估集：每题 = (问题, [关键词列表])
# 判定规则：答案里出现关键词 → 算这题过。关键词从「笔记原文」里挑，别编。
# ------------------------------------------------------------
TESTS = [
    ("char_count 全是 7 是怎么回事", ["len(parts)", "列表"]),
    ("return 缩进在 for 里面只读到一条数据", ["缩进", "for"]),
    ("pip install 报 Fatal error 怎么办", ["python -m pip", "路径"]),
    ("JSONDecodeError Expecting value 是什么问题", ["损坏"]),
    ("import 之后 data1.json 每次都被重置", ["顶层", "__main__"]),
    ("TypeError: Object of type date is not JSON serializable", ["str(", "字符串"]),
    # 空A：你自己出一道题——从笔记里挑一个坑，关键词必须能在笔记里找到
    ("幽灵 import 是怎么来的", ["自动补全"]),
    # 空B：幻觉测试题——问一个笔记里肯定没有的问题，关键词填 ["不知道"] 之类
    #      期望它老实说不知道，而不是瞎编
    ("Python 怎么连接 MySQL 数据库", ["不知道"]),
    ("同一个名字出现了两处定义，import 到的是什么", ["空壳", "只能有一处定义"]),
    ("改完发号规则后，打印出的编号从16开始而不是1，为什么？怎么修？", ["n = 1", "计数器"]),
    ("函数没写 return，外面拿到 None 是怎么崩的", ["默认交回 None", "报错位置"]),
    ("等级分显示成了 95，原始值 A 丢了", ["换算后的结果", "重写"]),
    ("`rows.append(rows)` 把列表装进了自己里", ["列表本身", "套娃"]),
]

def run_eval():
    passed = 0
    for i, (question, keywords) in enumerate(TESTS, 1):
        if not question:      # 跳过你还没填的空A
            continue
        res = agent.invoke({"messages": [{"role": "user", "content": question}]})
        answer = res["messages"][-1].content        # 空1：取最后一条消息的正文
        hits = [k for k in keywords if k in answer]   # 空2：判断关键词在不在答案里
        ok = len(hits) == len(keywords)
        if ok:
            passed += 1                        # 空3：通过数加 1
        print(f"[{i}] {'PASS' if ok else 'FAIL'} | 命中 {len(hits)}/{len(keywords)} | {question}")
        if not ok:
            print(f"     答案前80字: {answer[:80]}")

    total = sum(1 for q, _ in TESTS if q)
    print(f"\n通过 {passed}/{total}")

if __name__ == "__main__":
    run_eval()
