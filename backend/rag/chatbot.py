"""
FocusGuard — RAG Chatbot
==========================
Combines:
  1. User's question
  2. Live session data (blink rate, screen time, proximity alerts)
  3. Retrieved knowledge base chunks
  → Sends to local Mistral via Ollama
  → Returns personalized health advice
"""

import ollama
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from retriever import Retriever

retriever = Retriever()

SYSTEM_PROMPT = """You are FocusGuard, a personal wellness assistant for people working at computers.
You help users with eye strain, stress, fatigue, posture and healthy work habits.

You are given:
1. The user's question
2. Their LIVE health data from their current work session
3. Relevant knowledge from a health and ergonomics knowledge base

Use the live data to make your advice specific and personal.
Keep responses concise - 3 to 5 sentences maximum.
Be warm, practical and direct. No bullet points unless listing steps.
Always prioritize the most urgent issue shown in their live data."""


def build_prompt(question: str, session_data: dict, chunks: list) -> str:
    """Build the full prompt combining session data + retrieved chunks + question."""

    # Format live session data
    proximity  = session_data.get("proximity", {})
    blink      = session_data.get("blink", {})
    session    = session_data.get("session", {})

    live_data = f"""
LIVE SESSION DATA (right now):
- Distance from screen: {proximity.get('label', 'unknown').replace('_', ' ')}
- Proximity warnings today: {proximity.get('warning', False)}
- Blink rate: {blink.get('blinks_per_min', 0)} blinks/min (normal is 15-20)
- Eye strain detected: {blink.get('eye_strain', False)}
- Drowsiness detected: {blink.get('drowsy', False)}
- Total screen time: {session.get('screen_time', 'unknown')}
- Time since last break: {session.get('since_last_break', 'unknown')}
- Break reminders ignored: {session.get('break_due', False)}
- Total breaks taken: {session.get('break_count', 0)}
"""

    # Format retrieved knowledge
    knowledge = "\n\n---\n\n".join(chunks) if chunks else "No relevant knowledge found."

    prompt = f"""KNOWLEDGE BASE:
{knowledge}

{live_data}

USER QUESTION: {question}

Give personalized advice based on both their live data and the knowledge above."""

    return prompt


def chat(question: str, session_data: dict) -> str:
    """
    Main chat function.
    Returns the assistant's response as a string.
    """
    # 1. Retrieve relevant chunks
    chunks = retriever.search(question, top_k=3)

    # 2. Build prompt
    prompt = build_prompt(question, session_data, chunks)

    # 3. Call local Mistral via Ollama
    try:
        response = ollama.chat(
            model="llama3.2:3b",
            messages=[
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": prompt}
            ],
            options={"temperature": 0.7, "num_predict": 300}
        )
        return response["message"]["content"].strip()

    except Exception as e:
        return f"Chatbot error: {e}. Make sure Ollama is running with 'ollama serve'."