# ============================================================
# 我的项目 · 第 2 步：把向量库接成 Agent 的工具
# 目标：问一个 Python 报错，Agent 自己去你的笔记里查，再回答
# 零件全是你在 04_最小Agent骨架默写里敲过的，只多了「查库」这个工具
# ============================================================

from agent_core import ask_agent


if __name__ == "__main__":
    while True:
        q = input("User: ")

        if q == "q":
            break

        answer = ask_agent(q)
        print(answer)




