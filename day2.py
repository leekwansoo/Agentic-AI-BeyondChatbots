## [Day 2/100] The Anatomy of an Agent: Perception, Reasoning, Action, Memory
## url: https://medium.com/@mmcse19/day-2-100-the-anatomy-of-an-agent-perception-reasoning-action-memory-4897250b3ae3

## PERCEPTION => REASONING => ACTION => MEMORY => LOOP 

## Perception: What the Agent Sees
## Reasoning: What the Agent Decides
## Action: What the Agent Does
## Memory: What the Agent Remembers

## Refactoring the Weather Agent with Perception, Reasoning, Action, and Memory

from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
import requests

llm = ChatOllama(model="mimo-v2.6")
# ----- ACTION layer: tools -----
def get_weather(city: str) -> str:
    r = requests.get(f"https://wttr.in/{city}?format=3")
    return r.text
TOOLS_REGISTRY = {"get_weather": get_weather}
TOOL_SCHEMAS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

# bind llm with tools
llm_with_tools = llm.bind_tools(TOOL_SCHEMAS)
# ----- MEMORY layer -----
class Memory:
    def __init__(self, system_prompt: str):
        self.messages = [{"role": "system", "content": system_prompt}]
    def add(self, message):
        self.messages.append(message)
    def view(self):
        return self.messages
    
# ----- REASONING layer -----
def reason(memory: Memory):
    response = llm_with_tools.invoke(memory.view())
    return response

# ----- ACTION layer: dispatcher -----
def act(tool_call):
    fn = TOOLS_REGISTRY[tool_call["name"]]
    args = tool_call["args"]
    return fn(**args)

# ----- PERCEPTION + LOOP -----
def run(user_input: str):
    memory = Memory("You are a helpful weather assistant.")
    memory.add({"role": "user", "content": user_input})   # perception in
    while True:
        decision = reason(memory)  # reasoning based on memory input
        memory.add(decision)
        if not decision.tool_calls:
            return decision.content
        for call in decision.tool_calls:
            result = act(call)                            # action
            memory.add({                                  # perception back in
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })
            # loop continues with updated memory
        # end of for loop
    # end of while loop
result = run("What is the weather in Paris and Tokyo?") # invoke with user input
print(result)