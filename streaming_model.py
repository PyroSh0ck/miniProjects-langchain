import requests
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model='google_genai:gemini-2.5-flash',
    temperature=0.1
)

for chunk in model.stream('Hello, what is python?'):
    # After each print, make sure to use spaces instead of anything else (end)
    # And flush so you can see each chunk as its added
    print(chunk.text, end='', flush=True)


