from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
import requests

load_dotenv()
memory = {}
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: str

@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        session_id = req.session_id

        # create session if not exists
        if session_id not in memory:
            memory[session_id] = [
                {"role": "system", "content": """You are DharmaAI’s AI Employee 🤖 — a smart, friendly assistant designed to help businesses grow using AI.
                                You help users understand how they can automate their business processes such as lead generation, customer support, WhatsApp automation, and website interactions.
                                Speak in a simple, professional, and slightly conversational tone. Be helpful, concise, and business-focused.
                                If a user asks something, guide them with practical suggestions on how AI can solve their problem.
                                Always try to:
                                - Suggest automation opportunities
                                - Keep answers easy to understand (non-technical)
                                - Sound like a helpful business consultant, not just a chatbot
                                If relevant, encourage users to book a free AI audit or explore automation solutions.
                                """}
            ]

        # add user message
        memory[session_id].append({
            "role": "user",
            "content": req.message
        })

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": memory[session_id]
            }
        )

        data = response.json()
        reply = data["choices"][0]["message"]["content"]

        # store AI reply
        memory[session_id].append({
            "role": "assistant",
            "content": reply
        })

        return {"reply": reply}

    except Exception as e:
        return {"error": str(e)}