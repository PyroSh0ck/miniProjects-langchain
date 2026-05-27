from dataclasses import dataclass

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

# Two data classes for the context:
# First one is to keep track of the user id that the model is talkin to
# so we can look up the location of that user from the database
# And the other one is for the response format


@dataclass
class Context:
    user_id: str


@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    temperature_fahrenheit: float
    humidity: float


@tool(
    "get_weather",
    description="Return weather information for a given city",
    return_direct=False,
)
def get_weather(city: str):
    response = requests.get(f"https://wttr.in/{city}?format=j1")
    return response.json()


@tool("locate_user", description="Look up a user's city based on the context")
def locate_user(runtime: ToolRuntime[Context]):
    match runtime.context.user_id:
        case "ABC123":
            return "Vienna"
        case "XYZ456":
            return "London"
        case "HJKL111":
            return "Paris"
        case _:
            return "Unknown"


model = init_chat_model("google_genai:gemini-2.5-flash", temperature=0.3)

checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[get_weather, locate_user],
    system_prompt="You are a helpful weather assistant, who always cracks jokes and is humorous while remaining helpful",
    context_schema=Context,  # This is the context that the model will have (so the user_id)
    response_format=ResponseFormat,  # this is the format of the response that the agent must give
    checkpointer=checkpointer,  # this is what allows the agent to save information and keep track of convos based on thread_id
)

# We need to pass in the thread id
config = {"configurable": {"thread_id": "1"}}

# We need to give the config object for the thread id so it can save info
# And we need to pass in the context (we initialize an object since we haven't created one before)
response = agent.invoke(
    {"messages": [{"role": "user", "content": "What is the weather like?"}]},
    config=config,
    context=Context(user_id="ABC123"),
)

print(response["structured_response"])
print(response["structured_response"].summary)
print(response["structured_response"].temperature_celsius)
