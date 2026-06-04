import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv('LLM_API_KEY'))

system_prompt = 'You are a clinical data extraction assistant.'
prompt = """You are a clinical discharge summary agent. Your job is to review the current state of data extraction and decide what action to take next.
Current extraction state: {}
Documents available: doc1
Sections still needing work: all
Conflicts detected: none
Flags raised so far: none
Steps taken so far: 0 / 30
Respond with ONLY a JSON object:
{
    "action": "EXTRACT_FROM_DOC",
    "rationale": "...",
    "target": "...",
    "details": "..."
}"""

config_dict = {
    'temperature': 0.1,
    'max_output_tokens': 8192,
    'system_instruction': system_prompt,
    'response_mime_type': 'application/json'
}

try:
    response = client.models.generate_content(
        model='gemini-flash-latest',
        contents=prompt,
        config=types.GenerateContentConfig(**config_dict),
    )
    print('SUCCESS:', response.text)
except Exception as e:
    print('ERROR:', e)
