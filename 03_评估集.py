# ============================================================
# 我的项目 · 第 3 步：评估集 —— 把"感觉答得不错"变成"8 题里几题对"
# 这步的重点不是写代码，是你来定「什么算答对」
# 下面 agent 部分照抄 02（你填过两遍了），空留在评估逻辑上
# ============================================================

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.tools import tool

DB = r"C:\dev\AI-RAG-Agent\P6_我的项目_Python踩坑助手\chroma_db"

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

model = ChatTongyi(
    model="qwen-max",
    temperature=0,
)

system_prompt = """
        你是王滔的 Python 踩坑助手。
        
        请严格根据提供的笔记内容回答用户问题。
        如果笔记内容无法回答问题，请回答“笔记里没有相关内容”。
        禁止补充笔记之外的知识。
        
        请按照以下格式回答：
        
        原因：说明问题为什么出现。
        解决：说明应该如何处理。
"""

# ------------------------------------------------------------
# 评估集：每题 = (问题, [关键词列表])
# 判定规则：答案里出现关键词 → 算这题过。关键词从「笔记原文」里挑，别编。
# ------------------------------------------------------------
TESTS = [
    ("char_count 全是 7 是怎么回事", ["len(parts)", "列表"]),
    ("return 缩进在 for 里面只读到一条数据", ["缩进", "for"]),
    ("pip install 报 Fatal error 怎么办", ["python -m pip", "路径"]),
    ("JSONDecodeError Expecting value 是什么问题", ["损坏"]),
    ("import 会把文件顶层代码执行一遍，为什么会导致 data1.json 被重置？", ["顶层", "__main__"]),
    ("TypeError: Object of type date is not JSON serializable", ["str(", "字符串"]),
    ("幽灵 import 是怎么来的", ["笔记里没有相关内容"]),
    #      期望它老实说不知道，而不是瞎编
    ("Python 怎么连接 MySQL 数据库", ["笔记里没有相关内容"]),
    ("同一个名字出现了两处定义，import 到的是什么", ['同名', 'import']),
    ("改完发号规则后，打印出的编号从16开始而不是1，为什么？怎么修？", ["n = 1", "计数器"]),
    ("函数没写 return，外面拿到 None 是怎么崩的", ['None', 'return']),
    ("等级分显示成了 95，原始值 A 丢了", ['to_score', '等级分']),
    ("`rows.append(rows)` 把列表装进了自己里", ['列表', '嵌套']),
# (
#     "import 顶层代码 data1.json 重置",
#     ["顶层", "__main__"]
# )
]

def run_eval():
    passed = 0
    for i, (question, keywords) in enumerate(TESTS, 1):
        if not question:
            continue
        search_result = search_notes.invoke(question)

        if search_result == "NO_MATCH":
            answer = "笔记里没有相关内容"
        else:
            prompt = f"""
        用户问题：
        {question}

        检索到的笔记：
        {search_result}
        """

            response = model.invoke([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ])

            answer = response.content
        hits = [k for k in keywords if k in answer]
        ok = len(hits) == len(keywords)
        if ok:
            passed += 1
        print(f"[{i}] {'PASS' if ok else 'FAIL'} | 命中 {len(hits)}/{len(keywords)} | {question}")
        if not ok:
            print(f"        测试关键词: {keywords}")
            print(f"     答案前80字: {answer[:80]}")

    total = sum(1 for q, _ in TESTS if q)
    print(f"\n通过 {passed}/{total}")

if __name__ == "__main__":
    run_eval()




