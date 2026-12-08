# ==========================================================================================================
# Imports
# ==========================================================================================================

import asyncio
import json
import os
import gradio as gr
import uvicorn


from fastapi import FastAPI
from langchain_ollama import ChatOllama
from mcp_clients.base_http_client import MCPHTTPClient



# ==========================================================================================================
# Application
# ==========================================================================================================

class App():
    """GUI client application that extends the base HTTP client with Gradio interface."""

    def __init__(self, server_url: str, roots_dir: str):
        self.server_url = server_url
        self.roots_dir = roots_dir

        self.tools_cache = []
        self.prompts_cache = []

        self.client = None

        self.llm = ChatOllama(model=os.environ.get("OLLAMA_MODEL", "llama3.2:3b"), base_url="http://127.0.0.1:11434")


    async def user_intention_node(self, state: dict) -> dict:
        prompt = f"""
        From the message: {state['user_input']}, determine whether the user's wants to know:
            "the_deal": the exact discounts.
            "how_to": instructions on how to get the discounts.
            "when_to_use": validity of the discounts.
        Respond only with the specific keyword (one of the above).
        """
        response = await self.llm.ainvoke(prompt)

        if "the_deal" in response.content.lower():
            state["user_intent"] = "the_deal"
        elif "how_to" in response.content.lower():
            state["user_intent"] = "how_to"
        elif "when_to_use" in response.content.lower():
            state["user_intent"] = "when_to_use"
        else:
            state["user_intent"] = "unknown"


    async def prompt_generating_node(self, state: dict) -> dict:
        prompt = f"What is the user looking for, according to: {state['user_input']}?"
        response = await self.llm.ainvoke(prompt)

        state["rag_prompt"] = f"{response.content}"


    async def retrieve_partner_info_node(self, state: dict) -> dict:
        result = await self.client.call_tool("retrieve_partner_info", {"query": state["rag_prompt"], "intent": state["user_intent"]})

        state["retrieved_partners"] = result.content


    def build_rag_prompt(self, state: dict) -> str:
        if state['user_intent'] == "unknown":
            data = state['retrieved_partners']
        else:
            raw_data = json.loads(state['retrieved_partners'][0].text)
            data = raw_data[state['user_intent']]

        return f"QUERY: {state['user_input'][-1]}; HISTORY: {state['user_input'][:-1]}; RETRIEVED DATA: {data}"

    async def rag_node(self, state: dict):
        prompt = self.build_rag_prompt(state)
        print(f"RAG PROMPT: {prompt}")

        partial = ""
        async for chunk in self.llm.astream(prompt):
            partial += chunk.content
            state["rag_response"] = partial
            yield partial


    async def run_agentic_workflow(self, msg_input: str, history: list):
        history = history + [{"role": "user", "content": msg_input}]
        steps = []

        def thought(status="pending"):
            return {"role": "assistant", "content": "\n\n".join(steps),
                    "metadata": {"title": "🧠 Steps", "status": status}}

        state = {
            # skip the "Steps" bubbles from previous turns
            "user_input": [m["content"] for m in history
                           if not (m.get("metadata") or {}).get("title")],
            "user_intent": "",
            "rag_prompt": "",
            "retrieved_partners": {},
            "rag_response": "",
            "workflow_step": "start"
        }

        steps.append("⏳ Analyzing your question...")
        yield history + [thought()]

        await asyncio.gather(
            self.user_intention_node(state),
            self.prompt_generating_node(state),
        )
        steps.append(f"**Intent:** {state['user_intent']}")
        steps.append(f"**Search query:** {state['rag_prompt']}")
        steps.append("⏳ Retrieving partner info...")
        yield history + [thought()]

        await self.retrieve_partner_info_node(state)
        retrieved = "\n".join(getattr(c, "text", str(c)) for c in state["retrieved_partners"])
        steps.append(f"**Retrieved data:**\n{retrieved[:500]}")
        steps.append("⏳ Generating answer...")
        yield history + [thought()]

        async for partial in self.rag_node(state):
            yield history + [thought("done"), {"role": "assistant", "content": partial}]


    async def create_interface(self):
        self.client = MCPHTTPClient(server_url=self.server_url, roots_dir=self.roots_dir)
        await self.client.connect()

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