from openai import AsyncOpenAI
from app.core.config import settings

DASHSCOPE_API_KEY = settings.DASHSCOPE_API_KEY
DASHSCOPE_BASE_URL = settings.DASHSCOPE_BASE_URL
EMBEDDING_MODEL = settings.EMBEDDING_MODEL
EMBEDDING_DIMENSION = int(settings.EMBEDDING_DIMENSION)

embedding_client = AsyncOpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url=DASHSCOPE_BASE_URL,
)

async def get_embedding(text: str) -> list[float]:
    response = await embedding_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
        dimensions=EMBEDDING_DIMENSION,
    )
    return response.data[0].embedding