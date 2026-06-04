import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv('LLM_API_KEY'))

config = types.GenerateContentConfig(
    temperature=0.1,
    max_output_tokens=8192,
    response_mime_type='application/json'
)

print('Calling gemini-flash-lite-latest in JSON mode...')
start = time.time()
try:
    response = client.models.generate_content(
        model='gemini-flash-lite-latest',
        contents='Return {"status": "ok"}',
        config=config,
    )
    print(f'Success in {time.time()-start:.2f}s: {response.text}')
except Exception as e:
    print(f'Error in {time.time()-start:.2f}s: {e}')
