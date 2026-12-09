import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

def ask_groq(messages) -> str:
    """Ask Groq AI using either a list of message dicts or a string prompt."""
    try:
        # 1. API Key retrieval
        api_key = None
        if hasattr(st, 'secrets') and 'GROQ_API_KEY' in st.secrets:
            api_key = st.secrets["GROQ_API_KEY"]
        else:
            env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
            load_dotenv(env_path)
            api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            return "⚠️ Error: `GROQ_API_KEY` not found in `.env` or Streamlit secrets."

        # 2. Convert input to valid list format
        formatted_messages = []
        
        if isinstance(messages, str):
            formatted_messages = [
                {"role": "system", "content": "You are an expert plant pathologist."},
                {"role": "user", "content": messages}
            ]
        elif isinstance(messages, list):
            for item in messages:
                if isinstance(item, dict) and "role" in item and "content" in item:
                    content_text = str(item["content"]).strip()
                    if content_text:
                        formatted_messages.append({
                            "role": str(item["role"]),
                            "content": content_text
                        })

        if not formatted_messages:
            return "⚠️ Error: Message payload is empty."

        # 3. Call Groq API
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=formatted_messages,
            max_tokens=500,
            temperature=0.6
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ Error fetching response: {str(e)}"