from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DEEPSEEK_API_KEY: str
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-chat"

    CHECKPOINT_POSTGRES_URI: str
    APP_DATABASE_URL: str

    DASHSCOPE_API_KEY: str
    DASHSCOPE_BASE_URL: str
    EMBEDDING_MODEL: str
    EMBEDDING_DIMENSION: str

    ES_URL = str
    ES_USERNAME = str
    ES_PASSWORD = str
    ALIAS_NAME=str

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


settings = Settings()