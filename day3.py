## [Day 3/100] LLM Fundamentals Every Agent Builder Must Know (Tokens, Context, Sampling)
## url: https://medium.com/@mmcse19/day-3-100-llm-fundamentals-every-agent-builder-must-know-tokens-context-sampling-8c143e324d0e

## LLM Fundamentals: Tokens, Context, Sampling
## Tokens: The Currency of Everything
## Context: The Window into the Model's Mind
## Sampling: The Art of Generating Text

# Calculating the number of tokens when executing a prompt
import json

from langchain_ollama import ChatOllama
import tiktoken
from dotenv import load_dotenv
load_dotenv()
import os, json

llm = ChatOllama(model="mimo-v2.6")
prompt = "What is the weather in Paris and Tokyo?"
response = llm.invoke(prompt)
# for ollama model
print("Response:", response.content)
print("Input tokens:", response.response_metadata["prompt_eval_count"])
# for counting tokens using the LLM's built-in method
num_tokens = llm.get_num_tokens(prompt)
print(f"Number of tokens: {num_tokens}")