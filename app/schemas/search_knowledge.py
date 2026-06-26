from pydantic import BaseModel, Field

class SearchKnowledgeInput(BaseModel):
    targets: list[str] = Field(
        description=(
            "需要检索的知识库主题列表。"
            "一个独立主题对应一个 target。"
            "不要把多个主题合并成一个 target。"
        )
    )