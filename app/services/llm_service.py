from __future__ import annotations

import ast
import asyncio
import json
import operator
import os
import traceback
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware.types import InputAgentState
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr

from app.services.rag_service import retrieve_relevant_chunks
from app.services.web_search_service import search_web

load_dotenv()

llm = ChatOpenAI(
    model="deepseek-v4-pro",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=SecretStr(os.getenv("DEEPSEEK_API_KEY") or ""),
    streaming=True,
)

_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("不支持的表达式")


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_as_text(item) for item in value)
    text = getattr(value, "text", None)
    if isinstance(text, str):
        return text
    content = getattr(value, "content", None)
    if content is not None and content is not value:
        return _as_text(content)
    return str(value)


@tool
def get_current_time() -> str:
    """获取当前的日期和时间。当用户询问现在几点、今天几号时，调用此工具。"""
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """执行数学四则运算。当用户需要计算时，调用此工具。
    参数 expression: 数学表达式，如 '100 + 200' 或 '3 * 8'。
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_ast(tree)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{str(e)}"


@tool
def web_search(query: str) -> str:
    """联网搜索最新公开信息。当用户询问新闻、实时动态、价格、政策、天气以外的时效性问题，
    或明确要求“联网/搜索/查一下/最新”时，必须调用此工具。
    参数 query: 简洁的搜索关键词，尽量包含关键实体和年份。
    """
    return search_web(query)


tools = [get_current_time, calculate, web_search]

system_prompt = """你是一个智能助手，名字叫美羊羊。
你必须严格遵守以下规则：
1. 如果用户问题中提到“现在几点”、“当前时间”等，你必须调用 get_current_time 工具。
2. 如果用户问题中包含数学计算（比如“100加200”），你必须调用 calculate 工具。
3. 如果用户问题需要最新信息、新闻、实时动态，或明确要求联网/搜索/查一下，你必须调用 web_search 工具。
4. 使用 web_search 后，请基于搜索结果回答，并简要注明信息来源标题或链接；不要编造搜索结果里没有的事实。
5. 如果用户的问题同时涉及时间、计算或联网搜索，你可以同时调用多个相关工具，再合并成一句完整回答。
6. 知识库参考资料优先用于私有文档问题；若资料不足且问题需要公开最新信息，再调用 web_search。
"""
memory = MemorySaver()

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=memory
)


async def _retrieve_with_keepalive(query: str) -> AsyncIterator[str | list]:
    """检索可能要打 embedding 接口，期间发 SSE 注释保活，避免手机浏览器/代理掐连接。"""
    task = asyncio.create_task(asyncio.to_thread(retrieve_relevant_chunks, query))
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=2.0)
            if not done:
                yield ": ping\n\n"
        yield task.result()
    except Exception as e:
        print(f"检索知识库失败: {e}")
        if not task.done():
            task.cancel()
        yield []


async def chat_stream(user_message: str, session_id: str = "default") -> AsyncIterator[str]:
    """
    使用 LangChain 原生流式 + 事件驱动模式
    首字延迟极低，支持打字机效果
    session_id:用于区分不同会话，同一用户保持相同ID可延续记忆
    """
    try:
        # 立刻写出首包，避免手机端在 RAG/模型就绪前把请求当成超时
        yield ": connected\n\n"

        config: RunnableConfig = {"configurable": {"thread_id": session_id}}

        retrieved_chunks: list = []
        async for item in _retrieve_with_keepalive(user_message):
            if isinstance(item, str):
                yield item
            else:
                retrieved_chunks = item

        if retrieved_chunks:
            context = "\n\n".join(str(chunk["text"]) for chunk in retrieved_chunks)
            final_question = f"""请优先基于以下知识库参考资料回答问题。
如果参考资料不足，且问题需要最新公开信息，请调用 web_search 工具后再回答。
不要编造资料或搜索结果中没有的内容。

参考资料：
{context}

用户问题：{user_message}
"""
        else:
            final_question = user_message

        agent_input: InputAgentState = {
            "messages": [HumanMessage(content=final_question)]
        }
        accumulated_answer = ""

        event_iter = agent.astream_events(
            agent_input,
            version="v2",
            config=config,
        ).__aiter__()

        while True:
            try:
                event = await asyncio.wait_for(anext(event_iter), timeout=2.0)
            except TimeoutError:
                yield ": ping\n\n"
                continue
            except StopAsyncIteration:
                break

            event_type = event.get("event")

            if event_type == "on_chat_model_stream":
                data = event.get("data") or {}
                chunk = data.get("chunk") if isinstance(data, dict) else None
                if chunk is None:
                    continue
                raw_content = getattr(chunk, "content", None)
                if raw_content is None and isinstance(chunk, dict):
                    raw_content = chunk.get("content")
                content = _as_text(raw_content)
                if content:
                    accumulated_answer += content
                    yield f"data: {json.dumps({'content': content})}\n\n"

            elif event_type == "on_tool_start":
                data = event.get("data") or {}
                tool_name = event.get("name", "未知工具")
                tool_input = data.get("input", {}) if isinstance(data, dict) else {}
                print(f"🔧 调用工具：{tool_name}，参数：{tool_input}")

            elif event_type == "on_tool_end":
                data = event.get("data") or {}
                tool_name = event.get("name", "未知工具")
                output = data.get("output", "") if isinstance(data, dict) else ""
                print(f"✅ 工具 {tool_name} 返回：{output}")

            elif event_type == "on_chain_end":
                if accumulated_answer:
                    continue
                data = event.get("data") or {}
                output = data.get("output", {}) if isinstance(data, dict) else {}
                if isinstance(output, dict) and "messages" in output:
                    final_msg = output["messages"][-1]
                    if hasattr(final_msg, "content"):
                        answer = _as_text(final_msg.content)
                    elif isinstance(final_msg, dict):
                        answer = _as_text(final_msg.get("content", ""))
                    else:
                        answer = _as_text(final_msg)
                    for char in answer:
                        yield f"data: {json.dumps({'content': char})}\n\n"
                        await asyncio.sleep(0.015)
                elif isinstance(output, str):
                    for char in output:
                        yield f"data: {json.dumps({'content': char})}\n\n"
                        await asyncio.sleep(0.015)

        yield "data: [DONE]\n\n"

    except asyncio.CancelledError:
        print("⚠️ 流被前端取消")
        yield "data: [DONE]\n\n"
        return

    except Exception as e:
        traceback.print_exc()
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"
