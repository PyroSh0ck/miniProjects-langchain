# The point of this is to just show that Langchan can make code for
# any generic model it wants

import requests
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

# You can replace the model with any model and it'll still work
model = init_chat_model(model="google_genai:gemini-2.5-flash", temperature=0.1)

conversation = [
    SystemMessage("You are a helpful assistant for questions regarding programming"),
    HumanMessage("What is python?"),
    AIMessage("Python is an interpreted programming language"),
    HumanMessage("When was it released?"),
]

response = model.invoke(conversation)

print(response)
print(response.content)
