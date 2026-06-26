import operator
from typing import TypedDict, Annotated

from langgraph.graph import add_messages


class AgentState(TypedDict):
    user_input: str
    messages: Annotated[list,add_messages]
    pre_retrieve: list[str]
    context: dict
    searched_target_embeddings: list[list[float]]
    search_tool_calls: int
    logs: Annotated[list[str], operator.add]
