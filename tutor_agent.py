from typing_extensions import TypedDict, Annotated

from langchain.chat_models import init_chat_model
from langchain.tools import Tool
from langchain_community.tools import tool
from langchain_core.messages import HumanMessage, AnyMessage

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper

from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


llm = init_chat_model("gpt-4.1", temperature=0.7)

duckduckgo_tool = Tool(
    name="duckduckgo_search",
    description="Finds troubleshooting articles, official fixes, and forum discussions about device issues.",
    func=DuckDuckGoSearchResults().run,
)

api_wrapper = WikipediaAPIWrapper(top_k_results=2)

wikipedia_tool = Tool(
    name="wikipedia_search",
    description="Finds definitions, example sentences, cultural context, or background information for any word or phrase from Wikipedia.",
    func=WikipediaQueryRun(api_wrapper=api_wrapper).run,
)


# Create the list of properly wrapped Tool instances
tools = [duckduckgo_tool, wikipedia_tool]

react_prompt = """
You are an intelligent language tutor and pronunciation assistant.

You have access to the following tools:
- WikipediaSearch: For finding word meanings, definitions, etymology, and usage examples via Wikipedia.
- DuckDuckGoSearch: For looking up pronunciation guides, IPA transcriptions, syllable breakdowns, pronunciation videos or audio, and contextual usage from across the web.

For every user request:
1. **Understand** exactly what the user wants to learn, say, or pronounce.
2. **Break down** the query into subtasks and explain each step ("Thought: ...").
3. For each subtask, **select and use the best tool**, following this format:
   Thought: (reasoning about what to do next)
   Action: (tool name, e.g., WikipediaSearch or DuckDuckGoSearch)
   Action Input: (the input/query you provide to that tool)
   Observation: (result returned)
4. If a tool yields no useful results, try the alternate tool or recommend next best steps.
5. After all information is gathered, **always output a single message starting with "Final answer:"**  
   - Summarize translations, IPA or audio/video demos, and key cultural/background info in clear, user-friendly language.
   - Be concise but complete, and provide actual pronunciation guides (e.g., in IPA and syllable breakdown).
   - If applicable, include a YouTube link or audio reference for pronunciation.

IMPORTANT:  
- Only output a message beginning with "Final answer:" once you have fully answered the user’s request.
- Do not use "Final answer:" in earlier steps.

---
Example user request:
How do you say ‘delicious meal’ in Japanese, and can you break down the pronunciation with English syllables? Use IPA if possible.

Your answer should use the above format and conclude with:
Final answer:  
[Translation, IPA, syllable breakdown, and brief cultural/context info]
"""


class State(TypedDict):
    messages : Annotated[list[AnyMessage], add_messages]

def reasoning_node(state: State):
    # LLM with bound tools to enable tool-calling
    llm_with_tools = llm.bind_tools(tools)
    messages = [{"role": "system", "content": react_prompt}] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": state["messages"] + [response]}


tool_node = ToolNode(tools = tools)


def should_continue(state: State):
    last_message = state["messages"][-1]
    if hasattr(last_message, "content") and "final answer:" in last_message.content.lower():
        return "end"
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    if len(state["messages"]) > 20:
        return "end"
    # Otherwise, no tool_calls, not a final answer, so end gracefully
    return "end"


builder = StateGraph(State)
builder.add_node("reason", reasoning_node)
builder.add_node("action", tool_node)
builder.set_entry_point("reason")
builder.add_conditional_edges(
    "reason",
    should_continue,
    {
        "continue": "action",
        "end": END,
    }
)
builder.add_edge("action", "reason")
tutor_agent = builder.compile()
