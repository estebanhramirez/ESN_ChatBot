# ==========================================================================================================
# Imports
# ==========================================================================================================

import asyncio
import os
import gradio as gr
import uvicorn


from workflow import AgentWorkflow
from fastapi import FastAPI
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessageChunk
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

        self.llm = ChatOllama(model=os.environ.get("OLLAMA_MODEL", "llama3.2:3b"), base_url="http://127.0.0.1:11434", client_kwargs={"timeout": 120})
        self.reasoning_llm = ChatOllama(
            model=os.environ.get("OLLAMA_REASONING_MODEL", "phi4-mini:3.8b"),
            base_url="http://127.0.0.1:11434",
            temperature=0,
            num_predict=1,
            client_kwargs={"timeout": 120}
        )


    def add_user_message(self, message: str, history: list):
        return "", history + [{"role": "user", "content": message}]


    async def run_agentic_workflow(self, history: list):
        steps = ["⏳ Drafting a response..."]

        def thought(status="pending"):
            return {"role": "assistant", "content": "\n\n".join(steps), "metadata": {"title": "🧠 Reasoning...", "status": status}}

        def text_of(content):
            if isinstance(content, list):
                return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
            return content

        state = {
            "chat_history": [{"role": m["role"], "content": text_of(m["content"])} for m in history if not (m.get("metadata") or {}).get("title")][-10:],
            "current_answer": "",
            "user_intention": "",
            "next_node": "",
            "response_iterations": 0
        }
        yield history + [thought()]

        answer = ""
        partial, message_id = "", None
        async for mode, data in self.agent.compiled_workflow.astream(state, stream_mode=["updates", "messages"]):

            if mode == "messages":
                chunk, metadata = data
                # Skip tool messages and the nodes that don't write the answer
                if (not isinstance(chunk, AIMessageChunk)
                        or metadata["langgraph_node"] in ("user_intention", "check_sufficiency")):
                    continue

                if chunk.id != message_id:   # a new LLM call has started
                    partial, message_id = "", chunk.id
                partial += text_of(chunk.content)

                if partial:
                    yield history + [{**thought(), "content": partial}]
                continue

            for node, changes in data.items():
                steps.pop()  # remove the ⏳ line

                if node == "check_sufficiency": # on the `check_sufficiency` node, only the attributes `next_node` and `response_iterations` of the state are modified.
                    next_node = changes["next_node"]
                    if next_node == "done":
                        steps.append("✅ The answer is sufficient.")
                    else:
                        response_iterations = changes["response_iterations"]
                        if response_iterations >= 3:
                            steps.append("✅ The answer is sufficient.")
                        else:
                            steps.append("❌ The answer is not sufficient.")
                            steps.append("⏳ Improving the current response...")
                else: # on others nodes, only the attribute `current_answer` of the state is modified.
                    if node == "user_intention":
                        steps.append("⏳ Determining the user intention...")
                    else:
                        answer = changes["current_answer"]
                        steps.clear()
                        steps.append(answer)
                        steps.append("⏳ Checking the answer...")

                yield history + [thought()]

        yield history + [thought("done"), {"role": "assistant", "content": answer}]


    async def create_interface(self):
        self.client = MCPHTTPClient(server_url=self.server_url, roots_dir=self.roots_dir)
        await self.client.connect()
        self.agent = AgentWorkflow(client=self.client, llm=self.llm, reasoning_llm=self.reasoning_llm)

        with gr.Blocks(title="MCP HTTP Client") as interface:
            gr.Markdown("Chatbot")
            chat = gr.Chatbot(height=400)
            msg_input = gr.Textbox(label="Enter your message", placeholder='Message', max_length=2000)

            msg_input.submit(
                self.add_user_message, [msg_input, chat], [msg_input, chat], queue=False
            ).then(self.run_agentic_workflow, chat, chat)
        
        interface.queue(max_size=1, default_concurrency_limit=1)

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