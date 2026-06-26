from app.tools.tool_collection import tools as model_tools
from typing import Literal
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from app.core.config import settings
from app.agent.state import AgentState
from app.agent.nodes import add_human_message_node, retrieve_policy_node, pre_retrieve_node, llm_node

#启动项目  uv run uvicorn main:app --reload --port 8000

agent_graph = None
_checkpointer_cm = None


def create_graph_builder():
    graph = StateGraph(AgentState)

    # nodes
    graph.add_node("add_message_node", add_human_message_node)
    graph.add_node("retrieve_policy_node", retrieve_policy_node)
    graph.add_node("pre_retrieve_node", pre_retrieve_node)
    graph.add_node("llm_node", llm_node)
    graph.add_node("tools", ToolNode(model_tools))

    # conditions
    def pre_retrieve_condition(state) -> Literal["llm_node", "pre_retrieve_node"]:
        if state["pre_retrieve"]:
            return "pre_retrieve_node"
        return "llm_node"

    # edges
    graph.add_edge(START, "add_message_node")
    graph.add_edge("add_message_node", "retrieve_policy_node")
    graph.add_conditional_edges("retrieve_policy_node", pre_retrieve_condition)
    graph.add_edge("pre_retrieve_node", "llm_node")
    graph.add_conditional_edges("llm_node", tools_condition)
    graph.add_edge("tools", "llm_node")

    return graph


async def init_agent_graph():
    global agent_graph, _checkpointer_cm

    graph_builder = create_graph_builder()

    _checkpointer_cm = AsyncPostgresSaver.from_conn_string(
        settings.CHECKPOINT_POSTGRES_URI
    )

    checkpointer = await _checkpointer_cm.__aenter__()

    await checkpointer.setup()

    agent_graph = graph_builder.compile(checkpointer=checkpointer)


async def close_agent_graph():
    global _checkpointer_cm

    if _checkpointer_cm is not None:
        await _checkpointer_cm.__aexit__(None, None, None)


def get_agent_graph():
    if agent_graph is None:
        raise RuntimeError("agent_graph 尚未初始化，请检查 FastAPI lifespan 是否执行")

    return agent_graph


async def run_agent(message: str, thread_id: str) -> str:
    graph = get_agent_graph()

    result = await graph.ainvoke(
        {
            "user_input": message,
            "pre_retrieve": [],
            "context": {},
            "searched_target_embeddings": [],
            "search_tool_calls": 0,
        },
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )
    print("="*8+"开始打印日志"+"="*8)
    print("\n".join(result["logs"]))
    return result["messages"][-1].content