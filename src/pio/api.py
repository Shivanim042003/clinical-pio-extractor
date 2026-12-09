"""Small HTTP service around the quantized PIO extractor.

POST /extract  {"text": "<clinical-trial abstract>"}  ->  PIO spans as strict JSON.

The model itself runs in a local llama.cpp server (llama-server) loaded with the GGUF file;
this service only builds the prompt, calls the server, and validates the answer with the same
strict parser used for evaluation. Prompt construction goes through the server's own chat
template (/apply-template) so the text the model sees is the one it was trained and evaluated on.

Run (after starting llama-server on PIO_LLAMA_URL):
    set PYTHONPATH=src
    uvicorn pio.api:app --port 8000

Research demo, not a medical device or a clinical decision tool.
"""
from __future__ import annotations

import os
from typing import List, Optional

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .formatter import ELEMENTS, build_prompt, is_grounded, parse_prediction

SYSTEM_PROMPT = "/no_think"          # disables SmolLM3 reasoning mode, as in training and evaluation
LLAMA_URL = os.environ.get("PIO_LLAMA_URL", "http://127.0.0.1:8765").rstrip("/")
MAX_CHARS = int(os.environ.get("PIO_MAX_CHARS", "6000"))
MAX_NEW_TOKENS = int(os.environ.get("PIO_MAX_NEW_TOKENS", "768"))
TIMEOUT_S = float(os.environ.get("PIO_TIMEOUT_S", "300"))

app = FastAPI(title="Clinical PIO extractor", version="0.1.0")


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, description="One clinical-trial abstract (plain text).")


class ExtractResponse(BaseModel):
    valid: bool = Field(description="True if the model output parsed under the strict schema.")
    population: List[str] = []
    intervention: List[str] = []
    outcome: List[str] = []
    ungrounded: List[str] = Field(default=[], description="Returned spans not found verbatim in the input.")
    raw: Optional[str] = Field(default=None, description="Raw model output, only when valid is false.")


def _backend_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=502, detail="llama.cpp backend error at %s: %s" % (LLAMA_URL, exc))


def generate(text: str) -> str:
    """Render the chat prompt with the server's template, then complete it greedily."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(text)}]
    try:
        r = requests.post(LLAMA_URL + "/apply-template", json={"messages": messages}, timeout=TIMEOUT_S)
        r.raise_for_status()
        prompt = r.json()["prompt"]
        r = requests.post(LLAMA_URL + "/completion",
                          json={"prompt": prompt, "temperature": 0, "n_predict": MAX_NEW_TOKENS,
                                "cache_prompt": True}, timeout=TIMEOUT_S)
        r.raise_for_status()
        return r.json()["content"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise _backend_error(exc)


@app.get("/health")
def health() -> dict:
    try:
        ok = requests.get(LLAMA_URL + "/health", timeout=5).status_code == 200
    except requests.RequestException:
        ok = False
    return {"status": "ok" if ok else "backend_unavailable", "backend": LLAMA_URL}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is empty")
    if len(text) > MAX_CHARS:
        raise HTTPException(status_code=422,
                            detail="text has %d characters; the limit is %d (the model was trained on "
                                   "single abstracts)" % (len(text), MAX_CHARS))
    raw = generate(text)
    parsed = parse_prediction(raw)
    if parsed is None:
        return ExtractResponse(valid=False, raw=raw)
    ungrounded = [s for el in ELEMENTS for s in parsed[el] if not is_grounded(s, text)]
    return ExtractResponse(valid=True, ungrounded=ungrounded, **parsed)