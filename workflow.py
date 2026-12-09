import logging
import re


from typing import TypedDict, List
from langgraph.graph import StateGraph, END



logger = logging.getLogger(__name__)

SUFFICIENCY_SYSTEM_PROMPT = """You are a strict quality checker for a question-answering assistant.
You decide whether a draft answer can be shown to the user as-is, or whether it
must first be verified or improved using documents retrieved from a knowledge base.

Reply "rag" if ANY of these is true:
- The answer contains specific facts (names, numbers, dates, quotes, technical details) that cannot be verified from the conversation alone.
- The answer is vague, incomplete, or only partly addresses the user's latest question.
- The answer admits uncertainty or says it lacks information.
- The question is about domain-specific, internal, or up-to-date information.

Reply "done" ONLY if ALL of these are true:
- The answer directly and completely addresses the user's latest question.
- It is either general knowledge, a simple conversational reply (greeting, thanks, clarification), or fully supported by the conversation itself.
- Nothing in it needs fact-checking.

When unsure, reply "rag".

Respond with exactly one word, either rag or done. No explanation, no punctuation."""

SUFFICIENCY_USER_TEMPLATE = """<conversation>
{conversation}
</conversation>

<draft_answer>
{answer}
</draft_answer>

Does the draft answer need retrieval? Reply with one word: rag or done."""



class AgentState(TypedDict):
    user_input: List[str]
    current_answer: str
    next_node: str
    response_iterations: int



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
        print("Iteration:", state["response_iterations"])
        if state["response_iterations"] >= 3:
            return "done"
        else:
            if "rag" in state["next_node"]:
                return "rag"
            elif "api" in state["next_node"]:
                return "api"
            else:
                return "done"


    # NODES
    async def _check_sufficiency(self, state: AgentState) -> dict:
        print("Current answer:", state["current_answer"])
        messages = [
            ("system", SUFFICIENCY_SYSTEM_PROMPT),
            ("human", SUFFICIENCY_USER_TEMPLATE.format(
                conversation=state["user_input"],
                answer=state["current_answer"],
            )),
        ]
        response = await self.reasoning_llm.ainvoke(messages)

        text = response.content.strip().lower()
        # Strip reasoning blocks if the model emits them
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        # Robust parsing: take the last matching keyword, default to the safe option
        matches = re.findall(r"\b(rag|done)\b", text)
        decision = matches[-1] if matches else "rag"

        return {"next_node": decision, "response_iterations": state["response_iterations"] + 1}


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