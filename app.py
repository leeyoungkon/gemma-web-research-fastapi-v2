import base64
import logging
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from research import graph

app = FastAPI(title="Gemma 웹 리서치")
slot = BoundedSemaphore(1)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=800)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/research")
def research(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "질문을 입력하세요.")
    if not slot.acquire(blocking=False):
        raise HTTPException(429, "다른 조사가 진행 중입니다. 잠시 후 다시 시도하세요.")
    try:
        state = graph.invoke({"question": question})
        evidence = {}
        for claim in state["claims"]:
            ref = claim["ref"]
            if ref in evidence:
                continue
            i, j = map(int, ref.split("."))
            doc = state["docs"][i - 1]
            part = doc["parts"][j - 1]
            png = part["png"]
            evidence[ref] = {
                "title": doc["title"], "url": doc["url"], "text": part["text"],
                "png_base64": base64.b64encode(png).decode("ascii") if png else None,
            }
        return {"question": question, "claims": state["claims"], "evidence": evidence,
                "gap": state["gap"], "log": state["log"]}
    except Exception as exc:
        logging.exception("Research failed")
        raise HTTPException(502, "조사를 완료하지 못했습니다. Pod 로그와 Ollama 연결을 확인하세요.") from exc
    finally:
        slot.release()
