from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

texts = [
    "I love apples.",
    "I love oranges.",
    "I think pears taste very good.",
    "I hate bananas.",
    "I dislike raspberries.",
    "I despise mangos.",
    "I love Linux.",
    "I hate Windows.",
]

embedded_vectors = [embeddings.embed_query(text) for text in texts]
text_embedding_pairs = list(zip(texts, embedded_vectors))

vector_store = FAISS.from_embeddings(text_embedding_pairs, embedding=embeddings)

print(vector_store.similarity_search("What fruits does the person like?", k=3))
print(vector_store.similarity_search("What fruits does the person hate?", k=3))

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

retriever_tool = create_retriever_tool(
    retriever,
    name="kb_search",
    description="Search the small product / fruit knowledge base for information.",
)

agent = create_agent(
    model="google_genai:gemini-2.5-flash",
    tools=[retriever_tool],
    system_prompt="You are a helpful ai assistant. For questions about Macs, apples, or laptops, first call the kb_search tool to retrieve context, then answer succinctly. You may have to use it multiple times before answering",
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What three fruits does the person like and what three fruits does the person dislike?",
            }
        ]
    }
)

print(result)
print(result["messages"][-1].content)
