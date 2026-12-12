import asyncio
import os
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "JARVIS.html"
app = FastAPI(title="JARVIS AI Backend", version="1.0.0")

# This API uses no cookies or browser sessions. CORS allows the HTML to be
# hosted separately (for example, GitHub Pages) as well as on this Render app.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    system: str = Field(
        default="You are JARVIS, a helpful multilingual AI assistant.",
        max_length=20000,
    )
    messages: list[dict] = Field(min_length=1, max_length=12)
    max_tokens: int = Field(default=1800, ge=100, le=8000)
    mode: Literal["chat", "router", "cad"] = "chat"


def key_status():
    gemini = bool(os.getenv("GEMINI_API_KEY"))
    openai = bool(os.getenv("OPENAI_API_KEY"))
    claude = bool(os.getenv("ANTHROPIC_API_KEY"))
    return {
        "gemini_configured": gemini,
        "openai_configured": openai,
        "claude_configured": claude,
        "required_configured": gemini or openai or claude,
        "all_configured": gemini or openai or claude,
        "any_provider_configured": gemini or openai or claude,
        "gemini_core_ready": gemini,
    }


@app.get("/")
async def home():
    if not HTML_FILE.exists():
        raise HTTPException(status_code=500, detail="JARVIS.html file is missing")
    return FileResponse(HTML_FILE, media_type="text/html")


@app.get("/robot.jpg")
async def robot_image():
    image_file = BASE_DIR / "robot.jpg"
    if not image_file.exists():
        raise HTTPException(status_code=404, detail="robot.jpg is missing; upload it beside app.py")
    return FileResponse(image_file, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "JARVIS AI Backend", **key_status()}


def clean_messages(items):
    cleaned = []
    for item in items:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            cleaned.append({"role": role, "content": content[:30000]})
    return cleaned


async def ask_gemini(client, system, messages, limit):
    key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user",
         "parts": [{"text": m["content"]}]}
        for m in messages
    ]
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        params={"key": key},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": limit},
        },
    )
    if response.is_error:
        raise RuntimeError(f"Gemini API {response.status_code}: {response.text[:500]}")
    data = response.json()
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


async def ask_openai(client, system, messages, limit):
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    response = await client.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={
            "model": model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_completion_tokens": limit,
        },
    )
    if response.is_error:
        raise RuntimeError(f"OpenAI API {response.status_code}: {response.text[:500]}")
    return response.json()["choices"][0]["message"].get("content") or ""


async def ask_claude(client, system, messages, limit):
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    response = await client.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={"model": model, "max_tokens": limit, "system": system, "messages": messages},
    )
    if response.is_error:
        raise RuntimeError(f"Claude API {response.status_code}: {response.text[:500]}")
    return "".join(
        block.get("text", "")
        for block in response.json().get("content", [])
        if block.get("type") == "text"
    )


async def synthesise(client, system, messages, analyses, mode, limit):
    # Gemini combines the independent responses into the final JARVIS answer.
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    original = messages[-1]["content"]
    if mode == "router":
        task = "Combine the AI analyses into ONE correct JARVIS command. Return ONLY valid JSON as requested; no markdown."
    elif mode == "cad":
        task = "Merge the AI analyses into one coherent 3D design. Return ONLY valid compact JSON matching the CAD schema requested by the user. No markdown."
    else:
        task = (
            "Synthesize the independent answers into one accurate, useful response. "
            "Resolve disagreements cautiously, do not invent facts, and reply in the user's language."
        )
    bundle = "\n\n".join(f"{name} ANALYSIS:\n{answer}" for name, answer in analyses.items())
    prompt = f"USER REQUEST:\n{original}\n\n{bundle}\n\nTASK:\n{task}"
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        params={"key": os.environ["GEMINI_API_KEY"]},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.25, "maxOutputTokens": limit},
        },
    )
    if response.is_error:
        raise RuntimeError(f"Gemini synthesis API {response.status_code}: {response.text[:400]}")
    data = response.json()
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


@app.post("/api/chat")
async def chat(body: ChatRequest):
    state = key_status()
    if not state["required_configured"]:
        raise HTTPException(status_code=503, detail="Render Environment-ൽ കുറഞ്ഞത് ഒരു API key ചേർക്കുക: GEMINI_API_KEY, OPENAI_API_KEY, അല്ലെങ്കിൽ ANTHROPIC_API_KEY")

    messages = clean_messages(body.messages)
    if not messages:
        raise HTTPException(status_code=422, detail="No valid user/assistant messages supplied")

    timeout = httpx.Timeout(75.0, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        jobs = {}
        if state["gemini_configured"]:
            jobs["Gemini"] = ask_gemini(client, body.system, messages, body.max_tokens)
        if state["openai_configured"]:
            jobs["OpenAI"] = ask_openai(client, body.system, messages, body.max_tokens)
        if state["claude_configured"]:
            jobs["Claude"] = ask_claude(client, body.system, messages, body.max_tokens)

        results = await asyncio.gather(*jobs.values(), return_exceptions=True)
        analyses, errors = {}, {}
        for name, result in zip(jobs.keys(), results):
            if isinstance(result, Exception):
                errors[name] = str(result)[:500]
            elif isinstance(result, str) and result.strip():
                analyses[name] = result
            else:
                errors[name] = "Empty response"

        if not analyses:
            raise HTTPException(status_code=502, detail="AI providers did not return an answer: " + str(errors))

        try:
            if "Gemini" in analyses:
                final = await synthesise(client, body.system, messages, analyses, body.mode, body.max_tokens)
            elif "OpenAI" in analyses:
                final = await ask_openai(
                    client,
                    "Synthesize the following AI analyses into one final answer. Return JSON only for router/CAD mode; otherwise reply in the user's language.",
                    [{"role": "user", "content": str(analyses)}],
                    body.max_tokens,
                )
            else:
                final = next(iter(analyses.values()))
        except Exception as exc:
            final = next(iter(analyses.values()))
            errors["Synthesis"] = str(exc)[:500]

    return {
        "reply": final,
        "providers": {name: name in analyses for name in ("Gemini", "OpenAI", "Claude")},
        "partial": bool(errors),
        "provider_errors": errors,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
