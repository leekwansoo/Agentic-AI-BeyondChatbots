## Agentic AI Beyond Chatbots and Copilots

url: https://medium.com/towards-artificial-intelligence/day-1-100-what-is-agentic-ai-beyond-chatbots-and-copilots-63bf6cbec971

### Agent: 
An agent makes decisions and takes actions toward a goal, on its own, until the goal is met or it gives up trying.

It makes decisions. Not just predictions about the next word, but choices about what to do next. Search the web, or check the database first? Call the function with these arguments, or ask a clarifying question?

It takes actions. The output is not text for a human to read. The output is a function call, an API request, a SQL query, a write to a file, a message to another system. Real effects on real systems.

On its own. The human is not in the inner loop. You set a goal and the agent runs.

### A Tiny Example
Here is the smallest piece of code that illustrates the difference.

A chatbot call:

```text
from openai import OpenAI
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}]
)
print(response.choices[0].message.content)
```

### An agentic loop:

```text
from openai import OpenAI
import json, requests

client = OpenAI()
def get_weather(city: str) -> str:
    r = requests.get(f"https://wttr.in/{city}?format=3")
    return r.text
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
messages = [{"role": "user", "content": "What is the weather in Paris?"}]
while True:
    response = client.chat.completions.create(
        model="gpt-4o", messages=messages, tools=tools
    )
    msg = response.choices[0].message
    messages.append(msg)
    if not msg.tool_calls:
        print(msg.content)
        break
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = get_weather(args["city"])
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": result,
        })
```

### Fewer than thirty lines, but everything is here.

There is a goal (answer the question). There is a tool (get_weather). There is memory (the messages list). There is a loop (the while True that runs until the model decides it has the answer).

This is an agent. A small one, with one tool and a trivial goal, but the same skeleton scales to a system that books flights, reviews code, or triages support tickets. Every project in this series will live inside that pattern.

### What You Will Build in This Series
Across the next 99 posts, you will go from this small weather agent to systems with real memory that survives across sessions, retrieval pipelines that ground answers in your own documents, multi-agent teams that hand work off between roles, agents running on local models on your own laptop, production observability with Langfuse, and evaluation harnesses you can put in CI.

The final ten days are capstone projects. You will ship a customer support agent, a SQL analytics agent, a code review bot that posts on GitHub PRs, a voice assistant running fully offline, and six others. Each one is built end to end with tests and traces. By Day 100 you will have a portfolio of agents, not a folder full of notebooks.

## Phase 1: Foundations of Agentic AI (Day 1/100 to 10/100)
1. What Is Agentic AI? Beyond Chatbots and Copilots
2.  The Anatomy of an Agent: Perception, Reasoning, Action, Memory
3.  LLM Fundamentals Every Agent Builder Must Know (Tokens, Context, Sampling)
4.  Prompt Engineering for Agents: System Prompts That Actually Work
5.  Tool Use and Function Calling, Explained from Scratch
6.  The ReAct Pattern: Reasoning Plus Acting in a Loop
7.  ✦ Chain-of-Thought, Tree-of-Thought, and Plan-and-Execute
8.  ✦ Agent Architectures Compared: Single, Multi-Agent, Hierarchical, Swarm
9.  ✦ Setting Up Your Dev Environment: Python, uv, .env, API Keys, Cost Caps
10. ✦ Your First Agent in Under 50 Lines of Python (No Framework)

##  Phase 2: Core LangChain Framework (Day 11/100 to 20/100)
1.  LangChain 101: Why It Exists, and When You Should (and Should Not) Use It
2.  LangChain Expression Language (LCEL): Composition Done Right
3.  ✦ Chains, Runnables, and the Pipe Operator in Practice
4.  Building Custom Tools the Right Way
5.  LangChain Agents and the Trade-offs Between AgentExecutor, OpenAI Tools, and ReAct
6.  ✦ Document Loaders, Text Splitters, and Output Parsers
7.  ✦ Streaming, Async, and Batching in LangChain
8.  ✦ Callbacks, Tracing, and Custom Handlers
9.  ✦ Error Handling, Timeouts, and Retry Strategies
10. ✦ LangChain in Production: Anti-patterns to Avoid


##  Phase 3: LangGraph for Graph Orchestration (Day 21/100 to 30/100)
1.  Why LangGraph? The Limits of Linear Chains
2.  LangGraph Fundamentals: Nodes, Edges, and State
3.  Designing State Schemas for Complex Agents
4.  Conditional Edges and Routing Logic
5.  ✦ Building Your First Stateful Agent with LangGraph
6.  ✦ Cycles, Loops, and Knowing When to Stop
7.  ✦ Human-in-the-Loop Workflows: Approvals, Edits, Interrupts
8.  ✦ Persistence and Checkpointing for Resumable Agents
9.  ✦ Subgraphs and Modular Multi-Agent Design
10. ✦ LangGraph Studio: Visual Debugging in Practice



##  Phase 4: Memory Management (Days 31/100 to 40/100)
1.  ✦ Why Memory Is the Hardest Part of Agentic AI
2.  ✦ Short-Term vs Long-Term Memory: A Practitioner’s Mental Model
3.  ✦ Conversation Buffer, Window, and Summary Memory Patterns
4.  ✦ Episodic, Semantic, and Procedural Memory in Agents
5.  ✦ Vector-Based Memory: Embeddings 101 for Agent Builders
6.  ✦ Mem0 in Practice: Persistent, Personalized Memory
7.  ✦ Rolling Your Own Memory Layer with Postgres and pgvector
8.  ✦ Knowledge Graphs as Memory: Neo4j, Memgraph, and Zep
9.  ✦ Teaching an AI Agent to Forget: Memory Compression and Decay
10. ✦ AI Agent Memory Privacy: Isolate Users, Redact PII, Delete for Real

##  Phase 5: Retrieval-Augmented Generation (Days 41 to 55)
1.  ✦ RAG Fundamentals: Why Your LLM Needs Retrieval, Not a Bigger Context Window
2.  ✦ How to Choose an Embedding Model for RAG (Without Trusting the Leaderboard)
3.  ✦ Vector Database Comparison for RAG: pgvector, Qdrant, Pinecone, and More
4.  ✦ RAG Chunking Strategies: Why Half Your Answer Lands in the Wrong Chunk
5.  ✦ Hybrid Search for RAG: BM25 Finds What Your Vectors Miss
6.  ✦ Reranking for RAG: Retrieve Twenty, Keep the Four That Matter
7.  ✦ RAG Query Transformation: When HyDE, Multi-Query, and Step-Back Help
8.  ✦ Parent-Document and Sentence-Window Retrieval: Search Small, Answer Big
9.  ✦ Agentic RAG in LangGraph: Let the Agent Decide What to Retrieve
10. ✦ Self-RAG and Corrective RAG in LangGraph: Grade Before You Answer
11. GraphRAG: Microsoft’s Knowledge-Graph Approach to Retrieval
12. Multi-Modal RAG: Images, Tables, and Complex PDFs
13. Evaluating RAG with RAGAs, TruLens, and Custom Metrics
14. The Five Most Common RAG Failures and How to Fix Each
15. Shipping a Production RAG Pipeline End-to-End


## Phase 6: Local Models and Efficient Inference (Days 56 to 65)
1.  Why Run Local Models? Cost, Privacy, Latency, Offline
2.  Ollama: The Fastest Path to Running LLMs Locally
3.  LM Studio and llama.cpp for Power Users
4.  Quantization Demystified: GGUF, AWQ, GPTQ, INT4 vs INT8
5.  Picking a Small Language Model for Agent Work (Llama 3.x, Qwen, Phi, Mistral)
6.  Function Calling on Open Models (And Workarounds When It Breaks)
7.  Building an Agent on Ollama Plus LangChain, Step by Step
8.  Running Embeddings Locally with BGE, GTE, and Nomic
9.  Self-Hosted Inference at Scale: vLLM and TGI
10. Hybrid Architectures: Routing Between Local and Frontier Models

## Phase 7: Observability, Evaluation, and Production (Days 66 to 80)
1.  Why Observability Is Non-Negotiable for Agents
2.  Langfuse 101: Tracing Your First Agent
3.  Langfuse Sessions, Users, Tags, and Metadata in Depth
4.  Building Custom Dashboards and Alerts in Langfuse
5.  Langfuse vs LangSmith vs Phoenix vs Helicone: Picking a Stack
6.  Designing an Evaluation Strategy for Agentic Systems
7.  LLM-as-a-Judge: When to Trust It and When to Reach for Humans
8.  Golden Datasets and Regression Testing for Prompts
9.  Unit Testing Agent Components and Tools
10. Cost Tracking, Budget Guardrails, and Token Accounting
11. Latency Optimization: Caching, Streaming, and Parallel Tool Calls
12. Prompt Versioning and A/B Testing in Production
13. Security: Prompt Injection, Output Validation, and Sandboxing
14. Rate Limits, Retries, and Circuit Breakers
15. Deploying Agents: FastAPI, Docker, Serverless, and Background Workers


##  Phase 8: Advanced Patterns (Days 81 to 90)
1.  Multi-Agent Systems: Roles, Communication, Coordination
2.  CrewAI for Role-Based Agent Teams
3.  AutoGen: Microsoft’s Conversational Multi-Agent Framework
4.  Model Context Protocol (MCP) From First Principles
5.  Building and Publishing Your First MCP Server
6.  Voice Agents: Speech-to-Speech Pipelines with Low Latency
7.  Browser Agents and Web Automation (Playwright Plus LLM)
8.  Computer-Use Agents: How They Actually Work
9.  Reflection, Planning, and Self-Correction Loops
10. Agent-to-Agent Protocols and the Emerging Agentic Web

## Phase 9: Ten Production-Grade Capstone Projects (Days 91 to 100)
These are not toy demos. For each project you will ship a working repo, an evaluation harness, observability via Langfuse, deployment notes, and a short post-mortem on what broke and why. Treat these as portfolio pieces. Recruiters will look at them.

### Project 1: 
Customer Support Agent with Ticket Triage You will build a multi-tool agent that classifies tickets, drafts replies, escalates the hard cases, and writes results back to a real ticketing system. Skills covered: tool use, guardrails, and human-in-the-loop approvals.

### Project 2: 
Personal Research Assistant with Live Web and Long-Term Memory You will combine agentic RAG over the live web with Mem0 to build an assistant that remembers what you care about. Skills covered: query planning, source citation, and persistent user profiles.

### Project 3: 
Text-to-SQL Analytics Agent for Business Users You will turn natural language into safe, schema-aware SQL with automatic query repair and chart generation. Skills covered: structured outputs, retry logic, and database safety.

### Project 4: 
Document-Heavy Legal RAG with Citation Enforcement You will build a system that retrieves across hundreds of contract PDFs and refuses to answer without proper citations. Skills covered: hybrid search, re-ranking, and multi-modal extraction.

### Project 5: 
Multi-Agent Content Pipeline (Research, Draft, Edit, Publish) You will design a team of agents that hands off work between roles. Skills covered: CrewAI or LangGraph supervisor patterns, handoffs, and editorial review loops.

### Project 6: 
Code Review Agent That Posts on GitHub PRs You will build an agent that reads diffs, runs static analysis, and posts inline review comments. Skills covered: MCP integration, tool authentication, and idempotency.

### Project 7: 
Voice-Powered Personal Assistant Running on Local Models You will ship a fully offline assistant using Whisper, a small open model, and a local TTS engine. Skills covered: latency budgeting and function calling on weaker models.

### Project 8: 
Financial Analyst Agent with Real-Time Market Data You will build a tool-using agent with risk guardrails, structured outputs, and a back-tested eval suite. Skills covered: numerical accuracy, refusal logic, and time-aware reasoning.

### Project 9: 
Healthcare Symptom Triage with Safety Guardrails You will build a constrained agent that knows when not to answer. Skills covered: source-of-truth retrieval, refusal patterns, and red-team evaluation.

### Project 10: 
Building an Open-Source Agentic Workspace The final capstone. You will combine memory, RAG, multi-agent orchestration, MCP servers, and a web UI into one shippable open-source repo. Everything you have learned across 99 days, in one place.

##  How to Use This Series
Read one post a day, in order. The phases are sized so you can skip ahead if a topic is already familiar, but do not skip the project phase. The 10 capstone projects assume the concepts from phases 1 through 8, so build them in sequence.

Code along. Reading about agents will not make you good at building them. Every post will include a runnable code example. Type it out, break it, fix it, then move on.

Ship publicly. Push every project to GitHub. Write a short reflection at the end of each one. The post-mortem is where the real learning happens.

By Day 100, you will have read 100 posts, written 100 small projects worth of code, and shipped 10 portfolio-grade systems. You will be fluent in LangChain, LangGraph, Langfuse, vector databases, local model inference, multi-agent orchestration, and the production patterns that separate demos from real systems.