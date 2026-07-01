# xin-yu-agent

`xin-yu-agent` 是一个面向商城客服场景的 FastAPI RAG/Agent 服务。项目通过 LangGraph 编排对话流程，使用 DeepSeek 作为聊天模型，使用通义千问兼容的 embedding 接口生成向量，并结合 PostgreSQL + pgvector 的语义检索和 Elasticsearch BM25 检索，为客服问答提供知识库增强能力。

## 功能概览

- 流式客服对话：`/api/chat/stream`
- 知识库文档上传：`/api/rag/upload`
- 支持 `.txt`、`.md`、`.pdf`、`.docx` 文档解析
- 文档去重、父段落切分、子段落 embedding 入库
- PostgreSQL pgvector 向量检索 + Elasticsearch BM25 检索
- RRF 融合召回结果，并把父段落内容注入 LLM 上下文
- LangGraph checkpoint 保存会话状态
- 后台定时任务异步同步父段落到 Elasticsearch

## 技术栈

- Python 3.11+
- FastAPI / Uvicorn
- LangChain / LangGraph
- DeepSeek Chat API
- OpenAI-compatible Embedding API
- PostgreSQL / pgvector
- Elasticsearch 9.x / smartcn 中文分词
- SQLAlchemy async / asyncpg
- uv

## 项目结构

```text
.
+-- main.py                         # FastAPI 入口，注册路由和生命周期任务
+-- app
|   +-- api                         # HTTP 接口
|   +-- agent                       # LangGraph 状态图、节点、状态定义
|   +-- core                        # 配置读取
|   +-- llm                         # DeepSeek 客户端
|   +-- mcp                         # MCP 预留入口
|   +-- models                      # SQLAlchemy 模型
|   +-- postgres                    # PostgreSQL 异步连接
|   +-- rag                         # 文件读取、切分、embedding
|   +-- repository                  # PostgreSQL / Elasticsearch 访问层
|   +-- schemas                     # Pydantic 请求模型
|   +-- scheduled_task              # ES 索引同步定时任务
|   +-- service                     # 知识库业务服务
|   +-- tools                       # Agent 可调用的知识库检索工具
+-- scripts
|   +-- es_create.py                # 创建 ES 索引和别名
+-- docker-compose.yml              # Elasticsearch 本地服务
+-- pyproject.toml                  # 项目依赖
```

## 核心链路

### 知识入库

1. 调用 `POST /api/rag/upload` 上传文档。
2. 服务计算文档 hash，避免重复上传。
3. 解析文档内容，并切分为父段落。
4. 父段落继续切分为子段落，子段落生成 embedding。
5. 子段落写入 `agent_rag.knowledge_chunks`，父段落写入 `agent_rag.knowledge_fa_chunks`。
6. 同时写入 `agent_rag.es_fa_chunk_index_tasks`，由后台任务异步同步到 Elasticsearch。

### 对话检索

1. 调用 `POST /api/chat/stream` 发起流式对话。
2. LangGraph 先把用户消息加入会话状态。
3. 检索策略节点判断是否需要查本地知识库，并生成检索主题。
4. 检索节点同时使用：
   - pgvector 向量检索子段落
   - Elasticsearch BM25 检索父段落标题和内容
5. 通过 RRF 合并排序，取父段落原文作为上下文。
6. LLM 根据上下文流式输出答案。

## 环境准备

### 1. 安装依赖

```bash
uv sync
```

如果不使用 `uv`，也可以根据 `pyproject.toml` 使用其他 Python 包管理方式安装依赖。

### 2. 配置环境变量

在项目根目录创建 `.env`：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

CHECKPOINT_POSTGRES_URI=postgresql://user:password@localhost:5432/xin_yu_agent
APP_DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/xin_yu_agent

DASHSCOPE_API_KEY=your_dashscope_api_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSION=1536

ES_URL=http://localhost:9200
ES_USERNAME=elastic
ES_PASSWORD=elastic123456
ALIAS_NAME=rag_fa_chunk_current
```

注意：`CHECKPOINT_POSTGRES_URI` 给 LangGraph checkpoint 使用，`APP_DATABASE_URL` 给业务库 SQLAlchemy async 连接使用。

### 3. 准备 PostgreSQL

项目依赖 PostgreSQL 和 pgvector。创建数据库后，需要启用扩展并创建业务 schema/table：

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS agent_rag;

CREATE TABLE IF NOT EXISTS agent_rag.knowledge_fa_chunks (
    fa_chunk_hash varchar(64) PRIMARY KEY,
    content text NOT NULL,
    title text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    create_time timestamp NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_rag.knowledge_chunks (
    chunk_hash varchar(64) PRIMARY KEY,
    doc_hash varchar(64) NOT NULL,
    fa_chunk_hash varchar(64) NOT NULL,
    content text NOT NULL,
    embedding vector(1536) NOT NULL,
    create_time timestamp NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_doc_hash
    ON agent_rag.knowledge_chunks (doc_hash);

CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_fa_chunk_hash
    ON agent_rag.knowledge_chunks (fa_chunk_hash);

CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_embedding
    ON agent_rag.knowledge_chunks
    USING ivfflat (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS agent_rag.es_fa_chunk_index_tasks (
    fa_chunk_hash varchar(64) PRIMARY KEY,
    document jsonb NOT NULL,
    status varchar(32) NOT NULL,
    attempt_count integer NOT NULL DEFAULT 0,
    error_message text,
    update_time timestamp NOT NULL DEFAULT now(),
    last_attempt_time timestamp
);

CREATE INDEX IF NOT EXISTS idx_es_fa_chunk_index_tasks_status_update_time
    ON agent_rag.es_fa_chunk_index_tasks (status, update_time);
```

LangGraph checkpoint 相关表会在服务启动时通过 `checkpointer.setup()` 自动初始化。

### 4. 启动 Elasticsearch

```bash
docker compose up -d
```

创建中文分词索引和别名：

```bash
uv run python scripts/es_create.py
```

脚本默认创建索引 `rag_fa_chunk_v1`，并绑定别名 `rag_fa_chunk_current`。这个别名需要和 `.env` 中的 `ALIAS_NAME` 保持一致。

## 启动服务

```bash
uv run uvicorn main:app --reload --port 8000
```

启动时会执行两件事：

- 初始化 LangGraph Agent 和 PostgreSQL checkpoint。
- 启动 ES 索引同步后台循环，每 10 秒处理一次待同步任务。

服务启动后可以访问：

- Swagger 文档：`http://localhost:8000/docs`
- OpenAPI JSON：`http://localhost:8000/openapi.json`

## 接口示例

### 上传知识库文档

```bash
curl -X POST "http://localhost:8000/api/rag/upload" \
  -F "file=@./docs/refund_policy.pdf"
```

响应示例：

```json
{
  "message": "上传并入库成功",
  "filename": "refund_policy.pdf",
  "chunks": 8
}
```

### 流式聊天

```bash
curl -N -X POST "http://localhost:8000/api/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "10001",
    "session_id": "session-a",
    "user_input": "平台退款规则是什么？"
  }'
```

服务返回 Server-Sent Events：

```text
data: {"type":"token","content":"..."}

data: {"type":"done"}
```

`user_id` 和 `session_id` 会拼接成 LangGraph 的 `thread_id`，用于保持同一会话的上下文。

## 运行机制补充

- 文档整体用 `doc_hash` 去重，父段落用 `fa_chunk_hash` 去重。
- 向量检索返回子段落命中的父段落 hash，最终给 LLM 的上下文使用父段落全文。
- ES 同步任务先从 `pending` 变为 `processing`，同步成功后改为 `success`。
- `processing` 超过 5 分钟会被恢复为 `pending`。
- ES bulk 写入失败的任务会重试，超过 3 次后标记为 `failed`。
- 单轮对话最多调用 5 次知识库工具，单次工具调用最多检索 5 个主题。

## 常见问题

### 上传文档后聊天没有检索到内容

先确认后台任务是否已经把父段落同步到 Elasticsearch。默认同步循环每 10 秒执行一次，也可以检查 `agent_rag.es_fa_chunk_index_tasks` 表中的任务状态。

### 服务启动时报配置缺失

项目使用 `pydantic-settings` 读取 `.env`，`app/core/config.py` 中声明的字段都是必填配置。缺少 API key、数据库连接或 ES 配置都会导致启动失败。

### Elasticsearch 连接失败

确认 `docker compose up -d` 已启动容器，并且 `.env` 中的 `ES_URL`、`ES_USERNAME`、`ES_PASSWORD` 与 `docker-compose.yml` 一致。

### pgvector 维度报错

`knowledge_chunks.embedding` 当前按 `vector(1536)` 创建，必须和 `EMBEDDING_DIMENSION=1536` 保持一致。如果更换 embedding 模型或维度，需要同步修改表结构和配置。

## 开发备注

- 当前仓库没有 Alembic 迁移脚本，数据库初始化需要手动执行 README 中的 SQL。
- `app/mcp/rag_mcp_server.py` 目前是 TODO，占位未实现。
- 本地调试时可以优先通过 `uv run uvicorn main:app --reload --port 8000` 验证主流程。
