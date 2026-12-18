import os, re, time
import xml.etree.ElementTree as ET
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # JARVIS.html is served from another address, so allow cross-origin calls

KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash").strip()
GURL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
BASE = os.path.dirname(os.path.abspath(__file__))

@app.route("/")
def home():
    return send_from_directory(BASE, "JARVIS.html")


@app.route("/robot.jpg")
def robot():
    return send_from_directory(BASE, "robot.jpg")


@app.route("/api/ping")
def ping():
    return jsonify(ok=True)


@app.route("/api/health")
def health():
    ok = bool(KEY)
    return jsonify(gemini_configured=ok, any_provider_configured=ok, model=MODEL)


def to_contents(messages, files):
    out = []
    for m in messages or []:
        role = "model" if m.get("role") == "assistant" else "user"
        text = m.get("content")
        if not isinstance(text, str):
            text = str(text or "")
        out.append({"role": role, "parts": [{"text": text}]})
    if files and out:
        for f in files:
            if f.get("data") and f.get("mime"):
                out[-1]["parts"].append({"inline_data": {"mime_type": f["mime"], "data": f["data"]}})
    return out or [{"role": "user", "parts": [{"text": "hello"}]}]


@app.route("/api/chat", methods=["POST"])
def chat():
    if not KEY:
        return jsonify(detail="GEMINI_API_KEY Render-ൽ സെറ്റ് ചെയ്തിട്ടില്ല"), 500
    d = request.get_json(force=True, silent=True) or {}
    mode = d.get("mode", "chat")
    body = {
        "contents": to_contents(d.get("messages"), d.get("files")),
        "generationConfig": {"maxOutputTokens": int(d.get("max_tokens") or 1000), "temperature": 0.7},
    }
    if d.get("system"):
        body["system_instruction"] = {"parts": [{"text": d["system"]}]}
    if mode == "search":
        body["tools"] = [{"google_search": {}}]  # live Google Search grounding
    if "flash" in MODEL and mode != "search":
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}  # faster replies
    r = None
    for attempt in range(2):
        try:
            r = requests.post(GURL.format(MODEL), headers={"x-goog-api-key": KEY, "content-type": "application/json"},
                              json=body, timeout=90)
        except requests.RequestException as e:
            return jsonify(detail="Gemini ബന്ധപ്പെടാനായില്ല: " + str(e)[:120]), 502
        if r.status_code in (429, 500, 503) and attempt == 0:
            time.sleep(1.5)
            continue
        break
    if r.status_code != 200:
        try:
            msg = r.json().get("error", {}).get("message", "")
        except Exception:
            msg = r.text[:150]
        return jsonify(detail="Gemini error %s: %s" % (r.status_code, msg[:200])), 502
    j = r.json()
    cand = (j.get("candidates") or [{}])[0]
    reply = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", [])).strip()
    sources = []
    for c in (cand.get("groundingMetadata") or {}).get("groundingChunks", []):
        w = c.get("web") or {}
        if w.get("uri"):
            sources.append({"url": w["uri"], "title": w.get("title", "")})
    if not reply:
        return jsonify(detail="Gemini ഉത്തരം തന്നില്ല (%s)" % cand.get("finishReason", "empty")), 502
    return jsonify(reply=reply, sources=sources)


@app.route("/api/news")
def news():
    hl = request.args.get("hl", "ml")
    cfg = {"en": ("en-IN", "IN:en"), "hi": ("hi", "IN:hi"), "ml": ("ml", "IN:ml")}.get(hl, ("ml", "IN:ml"))
    try:
        r = requests.get("https://news.google.com/rss", params={"hl": cfg[0], "gl": "IN", "ceid": cfg[1]},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        titles = [(i.findtext("title") or "").strip() for i in ET.fromstring(r.content).iter("item")]
        titles = [re.sub(r"\s+-\s+[^-]+$", "", t) for t in titles if t]
        return jsonify(titles=titles[:30])
    except Exception as e:
        return jsonify(titles=[], detail=str(e)[:120]), 502


@app.route("/api/yt")
def yt():
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify(detail="പേര് വേണം"), 400
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "skip_download": True}) as y:
            e = (y.extract_info("ytsearch1:" + q, download=False).get("entries") or [None])[0]
        if e and e.get("id"):
            return jsonify(id=e["id"], title=e.get("title", q))
    except Exception:
        pass
    try:  # fallback: read the search page
        h = requests.get("https://www.youtube.com/results", params={"search_query": q},
                         headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en"}, timeout=15).text
        m = re.search(r'"videoId":"([\w-]{11})"', h)
        if m:
            return jsonify(id=m.group(1), title=q)
    except Exception:
        pass
    return jsonify(detail="വീഡിയോ കണ്ടെത്താനായില്ല"), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
