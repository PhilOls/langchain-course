from dotenv import load_dotenv
import os

load_dotenv(override=True)
print(os.environ.get(key="LANGSMITH_PROJECT"))

from typing import List
from pydantic import BaseModel, Field

# human_message="search for 5 job postings in semiconductor or EDA or AI industry for an engineer with 10+ years of design and verification experience in Paris/FR or Nice/FR area"
human_message = "search for 3 job postings for an AI engineer who knows LangChain in Paris/FR or Nice/FR area"

model = "gpt-6-luna"
# model="gemma3:270m"

search_tool = "custom"
search_tool = "langchain-tavily"

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

if search_tool == "custom":
    from tavily import TavilyClient

    tavily = TavilyClient()
elif search_tool == "langchain-tavily":
    from langchain_tavily import TavilySearch
else:
    if search_tool == None:
        print("No search_tool selected")
    else:
        print(f"Unknown search_tool: {search_tool}")
    exit

import time


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=List, description="List of sources used to generate the answer"
    )


@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)


llm = None
if model == "gpt-6-luna":
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-6-luna")
elif model == "gemma3:270m":
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model="gemma3:270m", temperature=0)
else:
    if model == None:
        print("No model selected")
    else:
        print(f"Unknown model: {model}")
    exit

if search_tool == "custom":
    tools = [search]
else:
    tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content=human_message)})
    print(result)
    # print(result['messages'][3].content[1]['text'])


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    elapsed = time.perf_counter() - start
    # print(f"main() took {elapsed:.3f}s using model {model}")
