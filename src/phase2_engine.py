import json
from typing import TypedDict
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

# 1. The Mock Tool
@tool
def mock_searxng_search(query: str) -> str:
    """Mock search tool that returns hardcoded headlines based on keywords."""
    query = query.lower()
    if "crypto" in query or "bitcoin" in query:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals."
    elif "ai" in query or "openai" in query:
        return "OpenAI releases new reasoning model; analysts predict job market shifts."
    elif "market" in query or "interest" in query or "fed" in query:
        return "Federal Reserve announces unexpected interest rate cut; markets rally."
    elif "climate" in query or "environment" in query:
        return "Global temperatures reach record highs; new carbon tax proposed."
    else:
        return "Generic news: Technology sector sees unprecedented growth and regulatory scrutiny."

# 2. Graph State
class GraphState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    final_post: str

# Pydantic models for structured output
class SearchQueryDecision(BaseModel):
    search_query: str = Field(description="The web search query to gather context")

class PostOutput(BaseModel):
    bot_id: str = Field(description="The ID of the bot generating the post")
    topic: str = Field(description="The topic of the post")
    post_content: str = Field(description="The 280-character post content")

# 3. Nodes
def decide_search(state: GraphState):
    """Node 1: LLM decides what topic to post about and formats a search query."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    structured_llm = llm.with_structured_output(SearchQueryDecision)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI bot with the following persona:\n{persona}\n\n"
                   "You need to write a post today. Decide what topic you want to post about "
                   "that aligns with your persona, and formulate a web search query to get the latest news on it."),
        ("human", "What will you search for?")
    ])
    
    chain = prompt | structured_llm
    result = chain.invoke({"persona": state["persona"]})
    return {"search_query": result.search_query}

def web_search(state: GraphState):
    """Node 2: Executes the mock web search tool."""
    query = state["search_query"]
    results = mock_searxng_search.invoke({"query": query})
    return {"search_results": results}

def draft_post(state: GraphState):
    """Node 3: LLM drafts the post using Persona + Context, formatting as strict JSON."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)
    structured_llm = llm.with_structured_output(PostOutput)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI bot with the following persona:\n{persona}\n\n"
                   "You must write a highly opinionated post (max 280 characters) based on the latest news context.\n"
                   "Bot ID: {bot_id}\n\n"
                   "News Context: {search_results}"),
        ("human", "Draft your post now.")
    ])
    
    chain = prompt | structured_llm
    result = chain.invoke({
        "persona": state["persona"], 
        "bot_id": state["bot_id"],
        "search_results": state["search_results"]
    })
    
    return {"final_post": result.model_dump_json()}

# 4. Orchestrator Construction
def build_engine():
    workflow = StateGraph(GraphState)
    
    workflow.add_node("decide_search", decide_search)
    workflow.add_node("web_search", web_search)
    workflow.add_node("draft_post", draft_post)
    
    workflow.add_edge(START, "decide_search")
    workflow.add_edge("decide_search", "web_search")
    workflow.add_edge("web_search", "draft_post")
    workflow.add_edge("draft_post", END)
    
    return workflow.compile()

def run_content_engine(bot_id: str, persona: str):
    engine = build_engine()
    initial_state = {
        "bot_id": bot_id,
        "persona": persona,
        "search_query": "",
        "search_results": "",
        "final_post": ""
    }
    result = engine.invoke(initial_state)
    return result["final_post"]
