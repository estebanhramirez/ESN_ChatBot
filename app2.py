# ==========================================================================================================
# Imports
# ==========================================================================================================

import asyncio
import json
import os
import gradio as gr
import uvicorn


from workflow import AgentWorkflow
from fastapi import FastAPI
from langchain_ollama import ChatOllama
from mcp_clients.base_http_client import MCPHTTPClient



# ==========================================================================================================
# Application
# ==========================================================================================================

class App():

    def __init__(self, server_url: str, roots_dir: str):
        self.server_url = server_url
        self.roots_dir = roots_dir

        self.client = None
        self.agent = None

        self.llm = ChatOllama(model=os.environ.get("OLLAMA_MODEL", "llama3.2:3b"), base_url="http://127.0.0.1:11434")
        self.reasoning_llm = ChatOllama(model=os.environ.get("OLLAMA_REASONING_MODEL", "phi4-mini:3.8b"), base_url="http://127.0.0.1:11434")


    async def run_agentic_workflow(self, msg_input: str, history: list):
        history = history + [{"role": "user", "content": msg_input}]
        steps = ["⏳ Drafting a first answer..."]

        def thought(status="pending"):
            return {"role": "assistant", "content": "\n\n".join(steps),
                    "metadata": {"title": "🧠 Reasoning...", "status": status}}

        def text_of(content):  # some Gradio versions return a list of blocks
            if isinstance(content, list):
                return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
            return content

        state = {
            # skip the "Steps" bubbles from previous turns
            "user_input": [text_of(m["content"]) for m in history if not (m.get("metadata") or {}).get("title")],
            "current_answer": "",
            "sufficiency": False,
            "last_node_visited": "",
        }
        yield history + [thought()]

        answer, last_node, sufficient = "", "", False

        async for update in self.agent.compiled_workflow.astream(state, stream_mode="updates"):
            for node, changes in update.items():
                steps.pop()  # remove the ⏳ line

                if node == "check_sufficiency":
                    next_node = changes["next_node"]
                    if next_node == "done":
                        steps.append("✅ The answer is sufficient.")
                    else:
                        steps.append("❌ The answer is not sufficient.")
                        steps.append("⏳ Searching partner info..." if last_node == "rag"
                                     else "⏳ Trying the API...")
                else:
                    last_node = node
                    if "current_answer" in changes:
                        answer = changes["current_answer"]
                        steps.append(f"**Draft from {node}:**\n{answer}")
                        steps.append("⏳ Checking the answer...")
                    else:
                        steps.append("⚠️ The API step is not implemented yet.")

                yield history + [thought()]

        if not sufficient:
            answer = f"{answer}"

        yield history + [thought("done"), {"role": "assistant", "content": answer}]


    async def create_interface(self):
        self.client = MCPHTTPClient(server_url=self.server_url, roots_dir=self.roots_dir)
        await self.client.connect()
        self.agent = AgentWorkflow(client=self.client, llm=self.llm, reasoning_llm=self.reasoning_llm)

        with gr.Blocks(title="MCP HTTP Client") as interface:
            gr.Markdown("Chatbot")
            chat = gr.Chatbot(height=400)
            msg_input = gr.Textbox(label="Enter your message", placeholder='Message')

            msg_input.submit(self.run_agentic_workflow, inputs=[msg_input, chat], outputs=[chat]).then(lambda: "", None, [msg_input])

        return (interface)



# ==========================================================================================================
# Beginning of execution
# ==========================================================================================================

async def main():
    host_app = App(
        server_url="http://127.0.0.1:8080",
        roots_dir="./"
    )

    interface = await host_app.create_interface()   # connects to MCP + builds the UI

    api = FastAPI()
    api = gr.mount_gradio_app(api, interface, path="/")

    config = uvicorn.Config(api, host="127.0.0.1", port=7860, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()   # blocks, so the container stays alive



if __name__ == "__main__":
    asyncio.run(main())