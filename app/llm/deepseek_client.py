from app.core.config import settings
from langchain_openai import ChatOpenAI

class DeepSeekClient:
    def __init__(self):
        self.api_key = settings.DEEPSEEK_API_KEY
        self.url = settings.DEEPSEEK_BASE_URL
        self.model = settings.DEEPSEEK_MODEL
        self.chat_model = ChatOpenAI(
            model=self.model,
            api_key=self.api_key,
            base_url=self.url,
            temperature=0,
            max_retries=2,
            streaming=True,
        )