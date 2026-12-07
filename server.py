import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="JARVIS Professional")
app.mount("/static", StaticFiles(directory="static"), name="static")

class ChatRequest(BaseModel):
    message: str

@app.get("/")
async def home():
    return FileResponse("index.html")

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "JARVIS", "gemini_configured": bool(os.getenv("GEMINI_API_KEY"))}

@app.post("/api/chat")
async def chat(body: ChatRequest):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured in Render Environment")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = (
        "You are JARVIS, a helpful professional AI assistant. Reply naturally. "
        "Detect whether the user is speaking Malayalam or English and reply in that language. "
        "Be clear about limitations and never claim to perform actions you cannot perform.\n\n"
        + body.message
    )
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(url, params={"key": key}, json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1200}
        })
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Gemini API error ({response.status_code}): {response.text[:500]}")
    data = response.json()
    try:
        answer = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        raise HTTPException(status_code=502, detail="Gemini returned an empty or unexpected response")
    return {"reply": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
