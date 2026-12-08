import logging


from typing import TypedDict, List
from langgraph.graph import StateGraph, END



logger = logging.getLogger(__name__)



class AgentState(TypedDict):
    user_input: List[str]
    current_answer: str
    sufficiency: bool
    last_node_visited: str



class AgentWorkflow:

    def __init__(self, client, llm):
        self.client = client
        self.llm = llm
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
        workflow.add_conditional_edges(
            "check_sufficiency",
            self._routing_function,
            {"rag": "RAG_answer", "api": "API_answer", "done": END},
        )
        workflow.add_edge("API_answer", END)

        # Entry point
        workflow.set_entry_point("raw_answer")

        return workflow.compile()


    def _routing_function(self, state: AgentState) -> str:
        if state["sufficiency"]:
            return "done"
        return "rag" if state["last_node_visited"] == "raw_answer" else "api"


    # NODES
    async def _check_sufficiency(self, state: AgentState) -> dict:
        prompt = (f"Does the answer '{state['current_answer']}' fully answer the query "
                  f"'{state['user_input'][-1]}'? Respond only YES or NO.")
        response = await self.llm.ainvoke(prompt)
        return {"sufficiency": response.content.strip().upper().startswith("YES")}


    async def _generate_raw_answer(self, state: AgentState) -> dict:
        prompt = (f"Answer this question: {state['user_input'][-1]}. "
                  f"Keep in mind the following conversation: {state['user_input'][:-1]}")
        response = await self.llm.ainvoke(prompt)
        return {"current_answer": response.content, "last_node_visited": "raw_answer"}


    async def _generate_RAG_answer(self, state: AgentState) -> dict:
        query = state["user_input"][-1]
        result = await self.client.call_tool(
            "retrieve_partner_info", {"query": query, "intent": "unknown"})
        print(result.content)
        prompt = (f"QUERY: {query}; HISTORY: {state['user_input'][:-1]}; "
                  f"RETRIEVED DATA: {result.content}")
        response = await self.llm.ainvoke(prompt)
        return {"current_answer": response.content, "last_node_visited": "RAG_answer"}


    async def _generate_API_answer(self, state: AgentState) -> dict:
        # Placeholder until you add the API call
        return {"last_node_visited": "API_answer"}