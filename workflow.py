import logging
import os
import re
import requests


from datetime import datetime, timezone
from dotenv import load_dotenv
from typing import TypedDict, List
from langgraph.graph import StateGraph, END



logger = logging.getLogger(__name__)

SUFFICIENCY_SYSTEM_PROMPT = """You are a router for a question-answering assistant.
Given a conversation and a draft answer, choose exactly one label.

Labels:
- rag: the user's question is about partnerships or discounts (partner companies, offers, deals, conditions, eligibility), and the draft answer is missing, vague, or unverified.
- api: the user's question is about events (dates, schedules, locations, registration, availability), and the draft answer is missing, vague, or unverified.
- done: the draft answer fully and directly answers the latest question and needs no verification. This includes greetings, thanks, clarifications, and general-knowledge replies.

Rules:
1. Decide the topic from the user's LATEST message, not from the draft answer.
2. Any specific fact about partnerships, discounts or events (names, numbers, dates, conditions) counts as unverified, unless the conversation itself already contains it.
3. If the draft says it lacks information or is unsure, never reply done.
4. If the answer needs checking but the topic fits neither rag nor api, reply rag.

Respond with exactly one word: rag, api or done. No explanation, no punctuation."""

SUFFICIENCY_USER_TEMPLATE = """<conversation>
{conversation}
</conversation>

<draft_answer>
{answer}
</draft_answer>

Label (rag, api or done):"""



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
        workflow.add_edge("API_answer", "check_sufficiency")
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
        print("RETRIEVING EVENTS DATA FROM THE API...")
        print(f"API_CONVERSATION: {state['user_input']}")
        API_KEY = os.getenv('x-api-key')
        BASE_URL = "https://apis.orbi.io/v1/departments"

        headers = {
            "x-api-key": API_KEY,
            "accept": "application/json"
        }

        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        from_ms = int(start.timestamp() * 1000)

        response = requests.get(
            f"{BASE_URL}/activities",
            headers=headers,
            params={"from": from_ms, "interval": "day"},
            timeout=10,
        )

        response.raise_for_status()

        payload = response.json()
        events_list = []
        for event in payload:
            event_info = f"TITLE: {event['title']}. DESCRIPTION: {event['description']}. LOCATION: {event['location']}"
            events_list.append(event_info)

        prompt = (f"Respond to: '{state['user_input'][-1]}', using this conversation: {state['user_input'][:-1]} and the following retrieved data: {events_list}")
        response = await self.llm.ainvoke(prompt)

        return {"current_answer": response.content}