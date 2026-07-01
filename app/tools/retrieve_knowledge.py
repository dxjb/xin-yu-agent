import json

from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from app.core.config import settings
from app.postgres.session import AsyncSessionLocal
from app.rag.get_embedding import get_embedding
from app.schemas.search_knowledge import SearchKnowledgeInput
from app.service.knowledge_service import KnowledgeService
from app.repository.elasticsearch_repository import ElasticsearchRepository

MAX_SEARCH_TOOL_CALLS = 5
MAX_TARGETS_CALL = 5
TOP_N = 10
FINAL_TOP_K = 5
MIN_CHUNK_SIMILARITY = 0.2
DUPLICATE_TARGET_THRESHOLD = 0.8


@tool(args_schema=SearchKnowledgeInput)
async def search_knowledge_batch(
    targets: list[str],
    runtime: ToolRuntime,
) -> Command:
    """
    批量检索知识库。

    使用规则：
    1. 一个独立主题对应一个 target。
    2. 不要把多个主题合并成一个 target。
    3. 每个主题只检索一次。
    4. 如果工具提示主题重复，不要继续围绕该主题检索。
    5. 如果没有检索到可靠资料，不要编造。
    """

    state = runtime.state

    tool_result = None
    search_tool_calls = state.get("search_tool_calls", 0)
    searched_embeddings = list(state.get("searched_target_embeddings", []))

    if search_tool_calls >= MAX_SEARCH_TOOL_CALLS:
        result = {
            "status": "blocked",
            "message": (
                "本轮对话已达到最大检索工具调用次数。"
                "请基于已有检索结果回答；如果资料不足，请说明知识库没有找到明确依据。"
            ),
        }
        tool_result = ToolMessage(
                        content=json.dumps(result, ensure_ascii=False),
                        tool_call_id=runtime.tool_call_id,
                    )
        return Command(
            update={
                "messages": [
                    tool_result
                ],
                "logs": [f"检索工具结果:{tool_result}"]
            }
        )

    if len(targets) > MAX_TARGETS_CALL:
        result = {
            "status": "blocked",
            "message": (
                f"检索被拒绝：单次最多允许检索 {MAX_TARGETS_CALL} 个主题。"
                "请减少 targets 数量后再检索。"
            ),
        }
        tool_result = ToolMessage(
                        content=json.dumps(result, ensure_ascii=False),
                        tool_call_id=runtime.tool_call_id,
                    )
        return Command(
            update={
                "messages": [
                    tool_result
                ],
                "logs": [f"检索工具结果:{tool_result}"]
            }
        )

    tool_result = dict()
    for target in targets:
        target = target.strip()
        if not target:
            continue
        # 1. target 转 embedding
        target_embedding = await get_embedding(target)

        # 2. 重复主题判断
        max_sim = max_cosine_similarity(target_embedding, searched_embeddings)
        if max_sim >= DUPLICATE_TARGET_THRESHOLD:
            tool_result[target] = {
                "status": "duplicate",
                "results": [],
                "message": (
                    f"该主题与已检索主题高度相似，相似度为 {max_sim:.2f}。"
                    "请勿重复检索相同主题。"
                ),
            }
            continue

        # 3. 记录本 target embedding
        searched_embeddings.append(target_embedding)

        retrieve_knowledge=await get_retrieve_knowledge(target,target_embedding)

        if not retrieve_knowledge:
            tool_result[target] = {
                "status": "no_match",
                "results": [],
                "message": f"没有找到与 {target} 相关的可靠资料"
            }
        else:
            tool_result[target] = {
                "status": "ok",
                "results": retrieve_knowledge,
                "message": f"找到{len(retrieve_knowledge)}条与{target}相关的资料"
            }

    tool_result = ToolMessage(
                    content=json.dumps(tool_result, ensure_ascii=False),
                    tool_call_id=runtime.tool_call_id,
                )
    return Command(
        update={
            "searched_target_embeddings": searched_embeddings ,
            "search_tool_calls": search_tool_calls + 1,
            "messages": [
                tool_result
            ],
            "logs": [f"检索工具结果:{tool_result}"]
        }
    )

async def pre_search_knowledge_batch(targets: list[str],):
    knowledge = dict()
    searched_embeddings = []
    for target in targets:
        target = target.strip()
        if not target:
            continue
        target_embedding = await get_embedding(target)
        max_sim = max_cosine_similarity(target_embedding, searched_embeddings)
        if max_sim >= DUPLICATE_TARGET_THRESHOLD:
            continue
        searched_embeddings.append(target_embedding)
        retrieve_knowledge = await get_retrieve_knowledge(target, target_embedding)
        knowledge[target] = retrieve_knowledge
    result = dict()
    result["searched_target_embeddings"] = searched_embeddings
    result["context"] = knowledge
    result["logs"]=[f"预检索结果:{knowledge}"]
    return result



import math
from collections.abc import Sequence

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """
    计算两个向量的余弦相似度。

    返回值范围大致为：
    - 1.0  表示方向几乎完全相同
    - 0.0  表示基本无关
    - -1.0 表示方向完全相反

    在 embedding 场景里，一般越接近 1 表示语义越相似。
    """
    if len(a) != len(b):
        raise ValueError(f"向量维度不一致: len(a)={len(a)}, len(b)={len(b)}")

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def max_cosine_similarity(
    target_embedding: Sequence[float],
    embeddings: Sequence[Sequence[float]],
) -> float:
    """
    计算 target_embedding 和一组历史 embedding 中的最大余弦相似度。
    用于判断当前检索主题是否和历史检索主题重复。
    """
    if not embeddings:
        return 0.0

    return max(
        cosine_similarity(target_embedding, old_embedding)
        for old_embedding in embeddings
    )

#向量检索,bm25搜索,合并结果,查询知识库
async def get_retrieve_knowledge(target:str,target_embedding:list[float]) -> list[str]:
    #检索向量
    retrieve = dict()
    async with AsyncSessionLocal() as db:
        async with db.begin():
            knowledge_service = KnowledgeService(db)
            results = await knowledge_service.search_by_vector(target_embedding, TOP_N)
            rank = 1
            for result in results:
                if result["fa_chunk_hash"] in retrieve:
                    continue
                retrieve[result["fa_chunk_hash"]] = {
                    "rank": rank
                }
                rank += 1
    async with ElasticsearchRepository() as es:
        bm25 = await es.search_by_bm25(settings.ALIAS_NAME, target, TOP_N)
    ids = set(retrieve.keys()) | set(bm25.keys())
    RRF = []
    k = 60
    for fa_chunk_hash in ids:
        rrf = 0
        if fa_chunk_hash in retrieve:
            rrf += 1 / (k + retrieve[fa_chunk_hash]["rank"])
        if fa_chunk_hash in bm25:
            rrf += 1 / (k + bm25[fa_chunk_hash]["rank"])
        RRF.append((fa_chunk_hash, rrf))
    RRF.sort(key=lambda x: -x[1])
    RRF = RRF[:FINAL_TOP_K]
    retrieve_knowledge = []
    async with AsyncSessionLocal() as db:
        async with db.begin():
            knowledge_service = KnowledgeService(db)
            for fa_chunk_hash, rrf in RRF:
                fa_chunk = await knowledge_service.get_fa_chunk_by_hash(fa_chunk_hash)
                if not fa_chunk:
                    continue
                retrieve_knowledge.append(fa_chunk["content"])
    return retrieve_knowledge
