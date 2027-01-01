from pydantic import BaseModel, Field
from agent_core import ask_agent
from fastapi import FastAPI, HTTPException

app = FastAPI()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        answer = ask_agent(request.question)
        return {"answer": answer}
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="踩坑助手暂时无法回答，请稍后重试",
        )

@app.get("/health")
def health():
    return {"status": "ok"}