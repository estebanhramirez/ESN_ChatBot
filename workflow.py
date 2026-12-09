import logging


from typing import TypedDict, List
from langgraph.graph import StateGraph, END



logger = logging.getLogger(__name__)



class AgentState(TypedDict):
    user_input: List[str]
    current_answer: str
    next_node: str



class AgentWorkflow:

    def __init__(self, client, llm, reasoning_llm):
        self.client = client
        self.llm = llm
        self.reasoning_llm = reasoning_llm
        self.compiled_workflow = self.build_workflow()


    def build_workflow(self):
        workflow = StateGraph(AgentState)

        # Nodes
        workflow.add_node("raw_answer", self._generate_raw_answer)
        workflow.add_node("check_sufficiency", self._check_sufficiency)
        workflow.add_node("RAG_answer", self._generate_RAG_answer)
        workflow.add_node("API_answer", self._generate_API_answer)

        # Edges
        workflow.add_edge("raw_answer", "check_sufficiency")
        workflow.add_edge("RAG_answer", "check_sufficiency")
        workflow.add_edge("API_answer", END)
        workflow.add_conditional_edges(
            "check_sufficiency",
            self._routing_function,
            {
                "rag": "RAG_answer",
                "api": "API_answer",
                "done": END
            },
        )

        # Entry point
        workflow.set_entry_point("raw_answer")

        return workflow.compile()


    def _routing_function(self, state: AgentState) -> str:
        if "rag" in state["next_node"]:
            return "rag"
        elif "api" in state["next_node"]:
            return "api"
        else:
            return "done"


    # NODES
    async def _check_sufficiency(self, state: AgentState) -> dict:
        print(f"CONVERSATION: {state['user_input']}")
        context = f"Based on the following conversation: {state['user_input']}, is the answer '{state['current_answer']}' ready to be output to the user?"
        instruction = f"Return the word 'rag' if the answer needs to be improved or fact-checked with retrieved information. Return the word 'done' otherwise."
        prompt = f"CONTEXT: {context}. TASK: {instruction}"
        response = await self.reasoning_llm.ainvoke(prompt)
        print(f"EVALUATION response: {response}")
        return {"next_node": response.content.strip().lower()}


    async def _generate_raw_answer(self, state: AgentState) -> dict:
        prompt = (f"Respond to: '{state['user_input'][-1]}', using this information: {" ".join(state['user_input'][:-1])}. Let me know if you need more information to answer.")
        response = await self.llm.ainvoke(prompt)
        return {"current_answer": response.content}


    async def _generate_RAG_answer(self, state: AgentState) -> dict:
        print(f"RAG_CONVERSATION: {state['user_input']}")
        result = await self.client.call_tool("retrieve_partner_info", {"query": state['user_input'][-1], "intent": "unknown"})
        prompt = (f"Respond to: '{state['user_input'][-1]}', using this conversation: {state['user_input'][:-1]} and the following retrieved data: {result.content}")
        response = await self.llm.ainvoke(prompt)
        return {"current_answer": response.content}


    async def _generate_API_answer(self, state: AgentState) -> dict:
        #TODOcall the events API
        return {"current_answer": state["current_answer"]}