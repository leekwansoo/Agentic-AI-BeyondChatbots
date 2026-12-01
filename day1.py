## [Day 1/100] What Is Agentic AI? Beyond Chatbots and Copilots
## url: https://medium.com/towards-artificial-intelligence/day-1-100-what-is-agentic-ai-beyond-chatbots-and-copilots-63bf6cbec971
# used ChatOllama iinstead ChatOpenAI for the LLM model

from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
import requests
from dotenv import load_dotenv
load_dotenv()

llm = ChatOllama(model="mimo-v2.6")
def get_weather(city: str) -> str:
    r = requests.get(f"https://wttr.in/{city}?format=3")
    return r.text

# defining the tools that the LLM can use
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }
}]

# binding tool to the LLM instance
llm_with_tools = llm.bind_tools(tools) 
# initial user message to start the conversation
messages: list[BaseMessage] = [HumanMessage(content="What is the weather in Paris?")]
# messages list in memory to keep track of the conversation

# Agentic AI loop: the LLM can call tools as needed
while True:
    response = llm_with_tools.invoke(messages)
    messages.append(response)
    if not response.tool_calls:
        print(response.content)
        break
    for call in response.tool_calls:
        if call["name"] != "get_weather":
            raise ValueError(f"Unknown tool: {call['name']}")
        result = get_weather(call["args"]["city"])
        messages.append(ToolMessage(content=result, tool_call_id=call["id"]))