from dotenv import load_dotenv
from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import ModelResponse, ModelRequest, wrap_model_call
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()

# The point of this middleware is to dynamically select the model based on the prompt

basic_model = init_chat_model(model="google_genai:gemini-2.5-flash-lite")
advanced_model = init_chat_model(model="google_genai:gemini-3.5-flash")


@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    message_count = len(request.state["messages"])

    if message_count > 3:
        model = advanced_model
    else:
        model = basic_model

    request.model = model
    return handler(request)


agent = create_agent(model=basic_model, middleware=[dynamic_model_selection])

response = agent.invoke(
    {
        "messages": [
            SystemMessage("You are a helpful assistant"),
            HumanMessage("What is 1 + 1?"),
        ]
    }
)

print(response["messages"][-1].content)
print(response["messages"][-1].response_metadata["model_name"])
