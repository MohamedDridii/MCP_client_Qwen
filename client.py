import asyncio
import json
from ollama import chat
from mcp import ClientSession
from mcp.client.sse import sse_client

SERVER_URL = "http://localhost:8001/sse"
MODEL = "qwen2.5:3b"


async def main():
    async with sse_client(SERVER_URL) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()

            tools = (await session.list_tools()).tools

            # Convert MCP tools to OpenAI-style tool schema
            tool_schemas = []
            for tool in tools:
                tool_schemas.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema,
                    },
                })

            print("\n💬 Local MCP Chat (type 'exit' to quit)\n")

            conversation = []

            while True:
                user_input = input("You: ")
                if user_input.lower() == "exit":
                    break

                conversation.append({"role": "user", "content": user_input})

                response = chat(
                    model=MODEL,
                    messages=conversation,
                    tools=tool_schemas
                )

                message = response["message"]

                # 🔥 TOOL CALL DETECTED
                if "tool_calls" in message:
                    for tool_call in message["tool_calls"]:
                        tool_name = tool_call["function"]["name"]
                        arguments = tool_call["function"]["arguments"]

                        print(f"\n⚙ Calling tool: {tool_name}\n")

                        tool_result = await session.call_tool(
                            tool_name,
                            arguments=arguments
                        )

                        # Add tool result to conversation
                        conversation.append({
                            "role": "tool",
                            "name": tool_name,
                            "content": str(tool_result)
                        })

                    # Call LLM again with tool result
                    final_response = chat(
                        model=MODEL,
                        messages=conversation
                    )

                    final_message = final_response["message"]["content"]
                    print(f"\nAssistant: {final_message}\n")

                    conversation.append({
                        "role": "assistant",
                        "content": final_message
                    })

                else:
                    print(f"\nAssistant: {message['content']}\n")
                    conversation.append(message)


if __name__ == "__main__":
    asyncio.run(main())
