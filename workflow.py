import logging
import os
import re
import requests


from datetime import datetime, timezone
from dotenv import load_dotenv
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END



logger = logging.getLogger(__name__)

SUFFICIENCY_SYSTEM_PROMPT = """You are a router for a question-answering assistant.
You receive a summary of a conversation and a first draft answer written WITHOUT access to any data.
Decide whether the draft can be shown as-is (3), or needs data from a knowledge base (1) or an events API (2).

First, identify the user's intention from the summary:
- PARTNERSHIPS: partner companies, discounts, offers, deals, conditions, eligibility.
- EVENTS: event titles, dates, schedules, locations, registration, availability.
- OTHER: anything else, including greetings, thanks, and general knowledge.

Reply "1" if the topic is PARTNERSHIPS.
Reply "2" if the topic is EVENTS.
Reply "3" if the topic is OTHER and the draft directly and completely answers the question.
Reply "0" otherwise.

Respond with exactly one digit: 0, 1, 2 or 3. No explanation, no punctuation."""

SUFFICIENCY_USER_TEMPLATE = """<summary>
{summary}
</summary>

<draft_answer>
{answer}
</draft_answer>

Which label applies? Reply with one digit: 0, 1, 2 or 3."""

GENERAL_KNOWLEDGE = "ESN stands for 'Erasmus Student Network'. ESN Twente has 6 local partners in Enschede, 19 National Partners in The Netherlands, and 19 international partners."



class AgentState(TypedDict):
    chat_history: List[str]
    current_answer: str
    user_intention: str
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
        workflow.add_node("user_intention", self._determine_user_intention)
        workflow.add_node("check_sufficiency", self._check_sufficiency)
        workflow.add_node("RAG_answer", self._generate_RAG_answer)
        workflow.add_node("API_answer", self._generate_API_answer)
        workflow.add_node("final_answer", self._generate_final_answer)

        # Edges
        workflow.add_edge(START, "user_intention")
        workflow.add_edge("user_intention", "raw_answer")

        workflow.add_edge("raw_answer", "check_sufficiency")
        workflow.add_edge("RAG_answer", "check_sufficiency")
        workflow.add_edge("API_answer", "check_sufficiency")
        workflow.add_conditional_edges(
            "check_sufficiency",
            self._routing_function,
            {
                "0": "raw_answer",
                "1": "RAG_answer",
                "2": "API_answer",
                "done": "final_answer"
            },
        )
        workflow.add_edge("final_answer", END)
        return workflow.compile()


    def _routing_function(self, state: AgentState) -> str:
        print("Iteration:", state["response_iterations"])
        if state["response_iterations"] >= 3:
            return "done"
        else:
            if "1" in state["next_node"]:
                return "1"
            elif "2" in state["next_node"]:
                return "2"
            elif "3" in state["next_node"]:
                return "done"
            else:
                return "0"


    # NODES
    async def _check_sufficiency(self, state: AgentState) -> dict:
        print("Current answer:", state["current_answer"])
        messages = [
            ("system", SUFFICIENCY_SYSTEM_PROMPT),
            ("human", SUFFICIENCY_USER_TEMPLATE.format(
                summary=state["user_intention"],
                answer=state["current_answer"],
            )),
        ]
        response = await self.reasoning_llm.ainvoke(messages)

        text = response.content.strip().lower()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        matches = re.findall(r"\b(0|1|2|3)\b", text)
        print(f"evaluation DIGIT: {matches}")
        decision = matches[-1] if matches else "0"

        return {"next_node": decision, "response_iterations": state["response_iterations"] + 1}


    async def _determine_user_intention(self, state: AgentState) -> dict:
        chat_history = [f"{state['chat_history'][i]["role"]}: {state['chat_history'][i]["content"]}" for i in range(len(state['chat_history']))]
        prompt = f"The user input: '{chat_history[-1]}'. What is the user looking for, according to the history of messages: '{chat_history[:-1]}'?"
        print(f"SEQUENCE OF USER MESSAGES: {prompt}")
        response = await self.llm.ainvoke(prompt)
        print(f"USER INTENTION: {response.content}")
        return {"user_intention": response.content}


    async def _generate_raw_answer(self, state: AgentState) -> dict:
        prompt = (f"{state['user_intention']}. Let me know if you need more information to answer.")
        response = await self.llm.ainvoke(prompt)
        return {"current_answer": response.content}


    async def _generate_RAG_answer(self, state: AgentState) -> dict:
        result = await self.client.call_tool("retrieve_partner_info", {"query": state['user_intention'], "intent": "unknown"})
        data = "\n".join(c.text for c in result.content if hasattr(c, "text"))
        prompt = (f"{state['user_intention']}. Use the following retrieved data to give an informed answer: {data}. Let me know if you need more information.")
        response = await self.llm.ainvoke(prompt)
        output_response = f"{response.content}\n\nMore information can be found at: https://esntwente.nl/discounts/"
        return {"current_answer": output_response}


    async def _generate_API_answer(self, state: AgentState) -> dict:
        load_dotenv()
        API_KEY = os.getenv('x-api-key')
        BASE_URL = "https://apis.orbi.io/v1/departments"

        headers = {"x-api-key": API_KEY, "accept": "application/json"}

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

        prompt = (f"{state['user_intention']}. Use the following data about events to give an informed answer: {events_list}. Let me know if you need more information.")
        response = await self.llm.ainvoke(prompt)

        output_response = f"{response.content}\n\nMore information can be found at: https://orbi.io/organizations/esn-twente.K6vjPg2E2Xsc8Y8g"
        return {"current_answer": output_response}


    async def _generate_final_answer(self, state: AgentState) -> dict:
        prompt = (f"Make the following answer '{state['current_answer']}' user-friendly. Output only the final answer. No explanation, no rationale.")
        response = await self.llm.ainvoke(prompt)
        return {"current_answer": response.content}