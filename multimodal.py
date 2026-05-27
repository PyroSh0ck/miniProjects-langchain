from base64 import b64encode

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model("google_genai:gemini-2.5-flash")

message = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the contents of this image."},
        {
            "type": "image",
            "base64": b64encode(open("image.png", "rb").read()).decode(),
            "mime_type": "image/png",
            # You can also use the url if its somewhere online
            # "url": "https://easydrawingguides.com/wp-content/uploads/2018/09/Shoe-08.png",
        },
    ],
}

response = model.invoke([message])

print(response.content)
