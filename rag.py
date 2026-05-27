from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# using a vector store + embedding model
# to find the most similar piece of content

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

texts = [
    "Apple makes very good computers.",
    "I believe Apple is innovative!",
    "I love apples.",
    "I am a fan of MacBooks.",
    "I enjoy oranges.",
    "I like Lenovo Thinkpads.",
    "I think pears taste very good.",
]

embedded_vectors = [embeddings.embed_query(text) for text in texts]
text_embedding_pairs = list(zip(texts, embedded_vectors))

vector_store = FAISS.from_embeddings(text_embedding_pairs, embedding=embeddings)

print(vector_store.similarity_search("Apples are my favorite food.", k=7))
# print(vector_store.similarity_search("Linux is a wonderful operating system", k=7))
