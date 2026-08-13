from langchain_openai import OpenAIEmbeddings
import json
import asyncio
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from app.services.rag_service import retrieve_relevant_chunks

load_dotenv()

llm = ChatOpenAI(
    model="deepseek-v4-pro",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    streaming=True,
)


embedding_model = OpenAIEmbeddings(
    model="text-embedding-v2",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)


@tool
def get_current_time() -> str:
    """获取当前的日期和时间。当用户询问现在几点、今天几号时，调用此工具。"""
    from datetime import datetime
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """执行数学四则运算。当用户需要计算时，调用此工具。
    参数 expression: 数学表达式，如 '100 + 200' 或 '3 * 8'。
    """
    try:
        if not all(c in "0123456789+-*/(). " for c in expression):
            return "错误：表达式包含非法字符"
        result = eval(expression)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{str(e)}"


tools = [get_current_time, calculate]

system_prompt = """你是一个智能助手，名字叫美羊羊。
你必须严格遵守以下规则：
1. 如果用户问题中提到“现在几点”、“当前时间”等，你必须调用 get_current_time 工具。
2. 如果用户问题中包含数学计算（比如“100加200”），你必须调用 calculate 工具。
3. **重要：如果用户的问题同时涉及时间和计算，你必须同时调用两个工具，然后将两个结果合并成一句完整的回答。**
"""
memory = MemorySaver()

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=memory
)


async def chat_stream(user_message: str, session_id: str = "default"):
    """
    使用 LangChain 原生流式 + 事件驱动模式
    首字延迟极低，支持打字机效果
    session_id:用于区分不同会话，同一用户保持相同ID可延续记忆
    """
    try:
        # 构建配置，传入thread_id
        config = {"configurable": {"thread_id": session_id}}

        # 1. 先检索相关文档
        retrieved_chunks = retrieve_relevant_chunks(user_message, top_k=3)
        # 2. 如果检索到内容，增强 prompt
        if retrieved_chunks:
            context = "\n\n".join([chunk["text"]
                                  for chunk in retrieved_chunks])
            augmented_prompt = f"""请基于以下参考资料回答问题。如果参考资料中没有相关信息，请明确告知用户“资料库中未找到相关信息”。

参考资料：
{context}

用户问题：{user_message}
"""
            # 用增强后的 prompt 替换原始 user_message
            final_question = augmented_prompt
        else:
            final_question = user_message

        # ===== 关键修复：使用 final_question 作为用户消息 =====
        messages = [{"role": "user", "content": final_question}]

        # 用于累积最终回答（防止某些事件类型不包含完整内容）
        accumulated_answer = ""

        # 异步遍历事件流
        async for event in agent.astream_events(
            {"messages": messages},
            version="v2",
            config=config
        ):
            event_type = event.get("event")

            # ======== ① 捕获模型逐字输出 ========
            if event_type == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", {})
                # 不同模型可能用不同的键，兼容处理
                if hasattr(chunk, "content") and chunk.content:
                    content = chunk.content
                    accumulated_answer += content
                    # 立即推送前端，实现打字机效果
                    yield f"data: {json.dumps({'content': content})}\n\n"
                elif isinstance(chunk, dict) and chunk.get("content"):
                    content = chunk["content"]
                    accumulated_answer += content
                    yield f"data: {json.dumps({'content': content})}\n\n"

            # ======== ② 捕获工具调用（可选，用于调试/日志） ========
            elif event_type == "on_tool_start":
                tool_name = event.get("name", "未知工具")
                tool_input = event.get("data", {}).get("input", {})
                print(f"🔧 调用工具：{tool_name}，参数：{tool_input}")

            elif event_type == "on_tool_end":
                tool_name = event.get("name", "未知工具")
                output = event.get("data", {}).get("output", "")
                print(f"✅ 工具 {tool_name} 返回：{output}")

            # ======== ③ 最终结果（兜底，如果上面的流没触发） ========
            elif event_type == "on_chain_end":
                # 只有当上面没有流式输出时，才从这里取完整答案
                if not accumulated_answer:
                    output = event.get("data", {}).get("output", {})
                    if isinstance(output, dict) and "messages" in output:
                        final_msg = output["messages"][-1]
                        if hasattr(final_msg, "content"):
                            answer = final_msg.content
                        else:
                            answer = final_msg.get("content", "")
                        for char in answer:
                            yield f"data: {json.dumps({'content': char})}\n\n"
                            await asyncio.sleep(0.015)
                    elif isinstance(output, str):
                        for char in output:
                            yield f"data: {json.dumps({'content': char})}\n\n"
                            await asyncio.sleep(0.015)

        # 发送结束标记
        yield "data: [DONE]\n\n"

    except asyncio.CancelledError:
        # 前端断开连接或主动停止
        print("⚠️ 流被前端取消")
        yield "data: [DONE]\n\n"
        return

    except Exception as e:
        import traceback
        traceback.print_exc()
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"
