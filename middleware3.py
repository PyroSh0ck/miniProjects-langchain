from time import time
from dotenv import load_dotenv
from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents.middleware import AgentMiddleware, AgentState

load_dotenv()

# You can define your own custom middleare using smth called hooks


class HooksDemo(AgentMiddleware):
    def __init__(self):
        super().__init__()
        self.start_time = 0.0

    def before_agent(self, state: AgentState, runtime):
        self.start_time = time()
        print("before agent function triggered")

    def before_model(self, state: AgentState, runtime):
        print("before model")

    def after_model(self, state: AgentState, runtime):
        print("after model")

    def after_agent(self, state: AgentState, runtime):
        print("time that after agent ran: ", time() - self.start_time)


# Note that you have to instantiate an object of that class for this middleware
agent = create_agent(model="google_genai:gemini-3.5-flash", middleware=[HooksDemo()])

response = agent.invoke(
    {
        "messages": [
            SystemMessage("You are a helpful assistant"),
            HumanMessage("What is PCA?"),
        ]
    }
)

print(response["messages"][-1].content)
