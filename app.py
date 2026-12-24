import base64
import logging

from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from research import graph


# ======================================================
# FastAPI Application Initialization
# ======================================================

app = FastAPI(title="Gemma Web Research")

# Allow only one research request at a time per process.

slot = BoundedSemaphore(1)


# ======================================================
# Request Data Model
# ======================================================

class Question(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=800
    )


# ======================================================
# Serve the Web Interface
# ======================================================

@app.get("/", include_in_schema=False)
def home():

    return FileResponse(
        Path(__file__).with_name("index.html")
    )


# ======================================================
# Health Check Endpoint
# ======================================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# ======================================================
# Research API Endpoint
# ======================================================

@app.post("/api/research")
def research(body: Question):

    question = body.question.strip()


    # Validate the research question.

    if not question:

        raise HTTPException(
            422,
            "Please enter a research question."
        )


    # Reject additional requests while another
    # research task is in progress.

    if not slot.acquire(blocking=False):

        raise HTTPException(
            429,
            "Another research task is in progress. "
            "Please try again shortly."
        )


    try:

        # Execute the LangGraph research workflow.

        state = graph.invoke({
            "question": question
        })


        # Prepare supporting evidence for verified claims.

        evidence = {}


        for claim in state["claims"]:

            ref = claim["ref"]


            # Skip duplicate evidence references.

            if ref in evidence:
                continue


            # Extract document and paragraph numbers.

            i, j = map(int, ref.split("."))


            # Retrieve the corresponding document
            # and supporting paragraph.

            doc = state["docs"][i - 1]

            part = doc["parts"][j - 1]

            png = part["png"]


            # Convert the PNG screenshot to Base64
            # for display in the web browser.

            evidence[ref] = {

                "title": doc["title"],

                "url": doc["url"],

                "text": part["text"],

                "png_base64": (
                    base64.b64encode(png).decode("ascii")
                    if png
                    else None
                )
            }


        # Return the research results to the browser.

        return {

            "question": question,

            "claims": state["claims"],

            "evidence": evidence,

            "gap": state["gap"],

            "log": state["log"]
        }


    except Exception as exc:

        # Record errors in the application logs.

        logging.exception("Research failed")


        raise HTTPException(
            502,
            "The research could not be completed. "
            "Please check the Pod logs and Ollama connection."
        ) from exc


    finally:

        # Release the semaphore to allow
        # the next research request.

        slot.release()