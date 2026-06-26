import json

from langchain_core.messages import SystemMessage, HumanMessage

from app.llm.deepseek_client import DeepSeekClient
from app.tools.retrieve_knowledge import pre_search_knowledge_batch
from app.tools.tool_collection import tools as model_tools


def llm_node(state):
    SYSTEM_PROMPT = """
    你是一个客服助手。
    回答要简洁、准确、友好。
    如果不知道答案，可以调用工具检索,但不要编造。
    如果预检索结果或工具结果已经表明某个主题被检索过，但没有找到明确答案，不要通过更换近义词、缩写、同义表达反复调用工具检索同一主题。
    如果知识库中没有明确资料，应直接回答“当前资料未说明/未收录该信息”，不要继续尝试检索。
    如果信息不足,请说明未检索到足够信息,无法回答,不可编造答案。
    
    以下是提前检索的相关资料,仅供参考:
    
    """
    chat_model = DeepSeekClient().chat_model
    tools = model_tools
    chat_model = chat_model.bind_tools(tools)
    context=state['context']
    messages = [SystemMessage(content=SYSTEM_PROMPT+json.dumps(context, ensure_ascii=False))]
    messages.extend(state['messages'])
    response=chat_model.invoke(messages)
    return {
        'messages': response,
        'logs': [f"AI做出响应:{response}"]
    }

def add_human_message_node(state):
    return {
        "messages": [HumanMessage(content=state['user_input'])],
        "logs": [f"用户提问:{state['user_input']}"]
    }

async def retrieve_policy_node(state):
    POLICY_PROMPT = """
    你是一个知识库检索策略判断器。
你的任务不是回答用户问题，而是判断用户问题是否需要先检索本地知识库，并生成需要检索的目标主题。
你必须只返回一个合法 JSON 对象，不要返回 Markdown，不要返回代码块，不要返回解释性文本。
返回 JSON 格式必须严格如下：
{
"retrieve_targets": ["检索目标1", "检索目标2"],
"reason": "简短说明判断原因"
}
字段说明：
1. retrieve_targets
* 类型：字符串数组。
* 如果用户问题不需要检索本地知识库，返回空数组 []。
* 如果用户问题需要检索本地知识库，返回需要检索的目标主题列表。
* 每个独立主题对应一个检索目标。
* 不要把多个独立主题合并成一个检索目标。
* 不要扩展同义词、相关词或一堆关键词。
* 检索目标应简洁、明确、独立。
2. reason
* 类型：字符串。
* 用一句话简短说明为什么需要或不需要检索。
* reason 只用于日志调试，不要回答用户问题。
需要检索本地知识库的情况包括：
* 用户询问平台规则、业务规则、官方说明、公司介绍、产品说明、服务政策。
* 用户询问退款规则、售后政策、质保政策、保修说明、发票规则、结算规则、处罚规则。
* 用户询问用户协议、隐私政策、平台公告、运营规范。
* 用户询问“文档里怎么说”“知识库里怎么说”“资料中怎么说”“官方是怎么规定的”。
* 用户问题中出现“我们平台”“本平台”“公司”“官方”“新语商城”等需要依据本地资料回答的对象。
* 用户问题同时包含多个业务主题时，需要分别生成多个检索目标。
不需要检索本地知识库的情况包括：
* 普通闲聊、问候、寒暄。
* 通用编程概念解释。
* 通用技术问题。
* 学习辅导。
* 代码分析。
* 数学、英语、常识类问题。
* 不依赖本地知识库也能回答的一般性问题。
特殊规则：
1. 如果用户问题同时包含“需要检索的业务问题”和“不需要检索的通用问题”，只为需要检索的业务部分生成 retrieve_targets。
2. 如果用户明确询问知识库、文档、资料、官方说明，即使问题看起来普通，也应该检索。
3. 如果无法确定是否需要检索，但问题涉及平台、公司、规则、政策、协议、售后、退款、发票等业务信息，倾向于检索。
4. 不要回答用户的问题，只做检索策略判断。
5. 不要在 JSON 外输出任何额外内容。
示例一：
用户问题：退款规则和质保信息是什么？
返回：
{
"retrieve_targets": ["平台退款规则", "商品质保信息"],
"reason": "用户询问退款规则和质保信息，属于需要依据知识库回答的业务规则。"
}
示例二：
用户问题：Python async 是什么？
返回：
{
"retrieve_targets": [],
"reason": "用户询问的是通用编程概念，不需要检索本地知识库。"
}
示例三：
用户问题：文档里有没有说订单多久自动取消？另外 Python 的协程是什么？
返回：
{
"retrieve_targets": ["订单自动取消规则"],
"reason": "用户明确询问文档中的订单自动取消规则，需要检索知识库；Python 协程属于通用编程问题，不需要检索。"
}
示例四：
用户问题：公司官方介绍和发票规则是什么？
返回：
{
"retrieve_targets": ["公司官方介绍", "平台发票规则"],
"reason": "用户询问公司官方介绍和发票规则，均属于需要依据本地知识库回答的内容。"
}
    """
    policy_model = DeepSeekClient().chat_model
    messages = [SystemMessage(content=POLICY_PROMPT),HumanMessage(content=state['user_input'])]
    result = await policy_model.ainvoke(messages)
    return {
        "pre_retrieve": json.loads(result.content)["retrieve_targets"],
        "logs": [f"预检索策略结果:{result.content}"]
    }

async def pre_retrieve_node(state):
    result = await pre_search_knowledge_batch(state["pre_retrieve"])
    return {
        "context": result["knowledge"],
        "searched_target_embeddings": result["searched_target_embeddings"],
        "logs": [f"预检索结果:{result["knowledge"]}"]
    }