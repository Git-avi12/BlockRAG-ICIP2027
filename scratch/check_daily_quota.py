from google import genai
import os
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

try:
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=["test query"],
    )
    print("gemini-embedding-001 SUCCESS!")
except Exception as e:
    print("gemini-embedding-001 ERROR:", e)
