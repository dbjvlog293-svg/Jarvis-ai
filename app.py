import asyncio
import html as htmllib
import os
import re
from urllib.parse import quote
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "JARVIS.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ONE shared client: keeps TLS connections warm, so every AI call skips the handshake.
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(80.0, connect=10.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=60, keepalive_expiry=120),
    )
    yield
    await app.state.client.aclose()


app = FastAPI(title="JARVIS AI Backend", version="2.0.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=800)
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
    # FIX: the 3D designer asks for 16000 tokens, the old limit (8000) rejected every design with HTTP 422.
    max_tokens: int = Field(default=1800, ge=100, le=16000)
    # chat = plain text, router = voice command JSON, cad = whole 3D design JSON, json = any other JSON job
    mode: Literal["chat", "router", "cad", "json", "search", "vision"] = "chat"
    # camera frames / PDFs / images for the vision + file-chat modes: [{"mime": "image/jpeg", "data": "<base64>"}]
    files: list[dict] = Field(default_factory=list, max_length=3)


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
    return FileResponse(image_file, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


UA = "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36"


@app.get("/api/yt")
async def youtube_first(request: Request, q: str):
    """Finds the first YouTube video id for a search so the app can play it in a card."""
    q = q.strip()[:120]
    if not q:
        raise HTTPException(status_code=422, detail="empty query")
    client = request.app.state.client
    try:
        r = await client.get(
            f"https://www.youtube.com/results?search_query={quote(q)}&sp=EgIQAQ%3D%3D",
            headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9", "Cookie": "CONSENT=YES+1"},
            timeout=12,
        )
        m = re.search(r'"videoRenderer":\{"videoId":"([\w-]{11})"', r.text)
        if not m:
            raise ValueError("no video")
        vid = m.group(1)
        t = re.search(r'"videoRenderer":\{"videoId":"' + vid + r'".*?"title":\{"runs":\[\{"text":"(.*?)"\}', r.text, re.S)
        title = htmllib.unescape(t.group(1).encode().decode("unicode_escape", "ignore")) if t else q
        return {"id": vid, "title": title[:140]}
    except Exception:
        raise HTTPException(status_code=404, detail="video not found")


@app.get("/api/news")
async def news(request: Request, hl: str = "ml"):
    """Top headlines from Google News RSS (no API key)."""
    client = request.app.state.client
    cfg = {"ml": ("ml", "IN", "IN:ml"), "en": ("en-IN", "IN", "IN:en"), "hi": ("hi", "IN", "IN:hi")}.get(hl, ("ml", "IN", "IN:ml"))
    try:
        r = await client.get(
            f"https://news.google.com/rss?hl={cfg[0]}&gl={cfg[1]}&ceid={cfg[2]}", headers={"User-Agent": UA}, timeout=12
        )
        titles = re.findall(r"<item>.*?<title>(.*?)</title>", r.text, re.S)
        clean = []
        for t in titles[:10]:
            t = htmllib.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", t)).strip()
            clean.append(re.sub(r"\s+-\s+[^-]+$", "", t))
        return {"titles": clean[:8]}
    except Exception:
        raise HTTPException(status_code=502, detail="news unavailable")


@app.get("/api/ping")
async def ping():
    return {"ok": True}


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "JARVIS AI Backend", **key_status()}


def clean_messages(items):
    """Valid, alternating user/assistant list that always starts with 'user' (Claude/Gemini reject anything else)."""
    cleaned = []
    for item in items:
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        content = content[:30000]
        if not cleaned and role == "assistant":
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] += "\n" + content
        else:
            cleaned.append({"role": role, "content": content})
    return cleaned


def split_files(files):
    out = []
    for f in files or []:
        mime, data = str(f.get("mime", "")), str(f.get("data", ""))
        if (mime.startswith("image/") or mime == "application/pdf") and data:
            out.append((mime, data))
    return out


async def ask_gemini(client, system, messages, limit, json_mode, files=None):
    key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
    ]
    for mime, data in split_files(files):
        contents[-1]["parts"].append({"inline_data": {"mime_type": mime, "data": data}})
    cfg = {"temperature": 0.35 if json_mode else 0.6, "maxOutputTokens": limit}
    if json_mode:
        cfg["responseMimeType"] = "application/json"  # clean JSON, no markdown fences, faster to parse
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key},
        json={"system_instruction": {"parts": [{"text": system}]}, "contents": contents, "generationConfig": cfg},
    )
    if response.is_error:
        raise RuntimeError(f"Gemini API {response.status_code}: {response.text[:300]}")
    data = response.json()
    try:
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError):
        raise RuntimeError(f"Gemini returned no text: {str(data)[:300]}")


async def ask_openai(client, system, messages, limit, json_mode, files=None):
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_completion_tokens": limit,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    fl = split_files(files)
    if fl:
        parts = [{"type": "text", "text": messages[-1]["content"]}]
        for mime, data in fl:
            if mime == "application/pdf":
                parts.append({"type": "file", "file": {"filename": "document.pdf", "file_data": f"data:{mime};base64,{data}"}})
            else:
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        body["messages"][-1] = {"role": "user", "content": parts}
    response = await client.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json=body,
    )
    if response.is_error:
        raise RuntimeError(f"OpenAI API {response.status_code}: {response.text[:300]}")
    return response.json()["choices"][0]["message"].get("content") or ""


async def ask_claude(client, system, messages, limit, json_mode, files=None):
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    fl = split_files(files)
    if fl:
        blocks = []
        for mime, data in fl:
            kind = "document" if mime == "application/pdf" else "image"
            blocks.append({"type": kind, "source": {"type": "base64", "media_type": mime, "data": data}})
        blocks.append({"type": "text", "text": messages[-1]["content"]})
        messages = [*messages[:-1], {"role": "user", "content": blocks}]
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
        raise RuntimeError(f"Claude API {response.status_code}: {response.text[:300]}")
    return "".join(
        block.get("text", "")
        for block in response.json().get("content", [])
        if block.get("type") == "text"
    )


async def ask_gemini_search(client, system, messages, limit):
    """Gemini + built-in Google Search grounding: live web answers (time-sensitive facts, news, prices...)."""
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
    ]
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": limit},
        },
    )
    if response.is_error:
        raise RuntimeError(f"Gemini search {response.status_code}: {response.text[:300]}")
    cand = response.json()["candidates"][0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    sources = [
        {"title": c["web"].get("title", ""), "url": c["web"].get("uri", "")}
        for c in cand.get("groundingMetadata", {}).get("groundingChunks", [])
        if c.get("web")
    ]
    return text, sources


async def ask_claude_search(client, system, messages, limit):
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    response = await client.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": limit,
            "system": system,
            "messages": messages,
            "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
        },
    )
    if response.is_error:
        raise RuntimeError(f"Claude search {response.status_code}: {response.text[:300]}")
    text, sources = "", []
    for block in response.json().get("content", []):
        if block.get("type") == "text":
            text += block.get("text", "")
        elif block.get("type") == "web_search_tool_result" and isinstance(block.get("content"), list):
            for item in block["content"]:
                if item.get("type") == "web_search_result":
                    sources.append({"title": item.get("title", ""), "url": item.get("url", "")})
    return text, sources


PROVIDERS = {"gemini": ask_gemini, "openai": ask_openai, "claude": ask_claude}


def provider_order(mode, state):
    names = [n for n in ("gemini", "openai", "claude") if state[f"{n}_configured"]]
    # PRIMARY_PROVIDER = who answers voice/chat (fastest wins), DESIGN_PROVIDER = who builds 3D designs.
    pref = os.getenv("DESIGN_PROVIDER" if mode in ("cad", "json") else "PRIMARY_PROVIDER", "").strip().lower()
    if mode == "vision" and not pref:
        pref = "gemini"
    if pref in names:
        names.remove(pref)
        names.insert(0, pref)
    return names


async def synthesise(client, system, messages, analyses, limit):
    # Optional slow "ensemble" mode (JARVIS_ENSEMBLE=1): Gemini merges several AI answers.
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    bundle = "\n\n".join(f"{name} ANALYSIS:\n{answer}" for name, answer in analyses.items())
    prompt = (
        f"USER REQUEST:\n{messages[-1]['content']}\n\n{bundle}\n\nTASK:\n"
        "Synthesize the independent answers into one accurate, useful response. Do not invent facts; "
        "reply in the user's language."
    )
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.25, "maxOutputTokens": limit},
        },
    )
    if response.is_error:
        raise RuntimeError(f"Gemini synthesis {response.status_code}")
    data = response.json()
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request):
    state = key_status()
    if not state["required_configured"]:
        raise HTTPException(
            status_code=503,
            detail="Render Environment-ൽ കുറഞ്ഞത് ഒരു API key ചേർക്കുക: GEMINI_API_KEY, OPENAI_API_KEY, അല്ലെങ്കിൽ ANTHROPIC_API_KEY",
        )
    messages = clean_messages(body.messages)
    if not messages:
        raise HTTPException(status_code=422, detail="No valid user/assistant messages supplied")

    client = request.app.state.client
    json_mode = body.mode in ("router", "cad", "json")
    # WEB SEARCH: live answers (Gemini Google Search -> Claude web search -> plain knowledge fallback)
    if body.mode == "search":
        for name, fn in (("gemini", ask_gemini_search), ("claude", ask_claude_search)):
            if not state[f"{name}_configured"]:
                continue
            try:
                text, sources = await asyncio.wait_for(fn(client, body.system, messages, body.max_tokens), 45)
                if text.strip():
                    return {"reply": text, "provider": name + "+search", "sources": sources[:5], "partial": bool(errors), "provider_errors": errors}
                errors[name] = "Empty response"
            except asyncio.TimeoutError:
                errors[name] = "search timeout"
            except Exception as exc:
                errors[name] = str(exc)[:300]
        body.mode = "chat"  # no search-capable provider worked: answer from knowledge instead
        errors["search"] = "web search unavailable, answered from model knowledge"

    # voice answers must be quick: fail over fast. Big 3D jobs may take longer.
    limit_s = 25 if body.mode in ("chat", "router") else 50 if body.mode == "vision" else 85
    files = [f for f in body.files if isinstance(f, dict)]
    if sum(len(str(f.get("data", ""))) for f in files) > 16_000_000:
        raise HTTPException(status_code=413, detail="ഫയൽ വളരെ വലുതാണ് (പരമാവധി ~12MB)")
    order = provider_order(body.mode, state)
    errors = {}

    # Optional old behaviour: ask every AI and merge (slow, 2 sequential rounds). Off by default.
    if os.getenv("JARVIS_ENSEMBLE") == "1" and body.mode == "chat" and len(order) > 1 and state["gemini_configured"]:
        results = await asyncio.gather(
            *[asyncio.wait_for(PROVIDERS[n](client, body.system, messages, body.max_tokens, False), limit_s) for n in order],
            return_exceptions=True,
        )
        analyses = {n.title(): r for n, r in zip(order, results) if isinstance(r, str) and r.strip()}
        if analyses:
            try:
                final = await synthesise(client, body.system, messages, analyses, body.max_tokens)
            except Exception:
                final = next(iter(analyses.values()))
            return {"reply": final, "provider": "ensemble", "partial": False, "provider_errors": {}}

    # FAST PATH: one provider answers; the next is used only if it fails.
    for name in order:
        try:
            text = await asyncio.wait_for(
                PROVIDERS[name](client, body.system, messages, body.max_tokens, json_mode, files), limit_s
            )
            if text and text.strip():
                return {
                    "reply": text,
                    "provider": name,
                    "partial": bool(errors),
                    "provider_errors": errors,
                }
            errors[name] = "Empty response"
        except asyncio.TimeoutError:
            errors[name] = f"timeout after {limit_s}s"
        except Exception as exc:
            errors[name] = str(exc)[:300]

    raise HTTPException(status_code=502, detail="AI providers did not return an answer: " + str(errors))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
