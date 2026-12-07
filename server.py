import os
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
ROOT=Path(__file__).resolve().parent
app=FastAPI(title="JARVIS AI Professional")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
class Chat(BaseModel):
 message:str
 history:list[dict]=[]
@app.get("/")
async def home(): return FileResponse(ROOT/"index.html")
@app.get("/api/health")
async def health(): return {"status":"ok","gemini_configured":bool(os.getenv("GEMINI_API_KEY"))}
@app.post("/api/chat")
async def chat(q:Chat):
 key=os.getenv("GEMINI_API_KEY")
 if not key: raise HTTPException(503,"Add GEMINI_API_KEY in Render Environment.")
 model=os.getenv("GEMINI_MODEL","gemini-2.5-flash")
 contents=[]
 for x in q.history[-10:]:
  if x.get("text"): contents.append({"role":"model" if x.get("role")=="assistant" else "user","parts":[{"text":str(x["text"])}]})
 contents.append({"role":"user","parts":[{"text":q.message}]})
 body={"system_instruction":{"parts":[{"text":"You are JARVIS. Reply in the user's language, including Malayalam. Give useful plans, clearly distinguish concepts from certified engineering designs. Never claim physical actions were performed."}]},"contents":contents,"generationConfig":{"temperature":0.7,"maxOutputTokens":1200}}
 async with httpx.AsyncClient(timeout=45) as c: r=await c.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",params={"key":key},json=body)
 if r.status_code>=400: raise HTTPException(r.status_code,"Gemini request failed: "+r.text[:350])
 try: return {"reply":"".join(p.get("text","") for p in r.json()["candidates"][0]["content"]["parts"])}
 except Exception: raise HTTPException(502,"Gemini returned no text.")
