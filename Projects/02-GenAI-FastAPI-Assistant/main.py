import os
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai

app = FastAPI(title="B.Tech GenAI Study Assistant API", version="1.0.0")

class PromptRequest(BaseModel):
    topic: str
    question: str

@app.get("/")
def health_check():
    return {"status": "online", "api_key_configured": bool(os.getenv("GEMINI_API_KEY"))}

@app.post("/ask")
def ask_assistant(req: PromptRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "mode": "local-demo",
            "topic": req.topic,
            "answer": f"[Demo Mode] Set GEMINI_API_KEY to generate live AI explanations for: '{req.question}'"
        }
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"Explain this {req.topic} concept clearly for a B.Tech student: {req.question}"
    )
    return {"mode": "live-gemini", "topic": req.topic, "answer": response.text}
