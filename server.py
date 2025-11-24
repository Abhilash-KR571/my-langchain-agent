import os
from typing import List, TypedDict, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain.tools import StructuredTool, tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langserve import add_routes

# --- DEFINE STATE SCHEMA ---
class UserState(TypedDict):
    name: Optional[str]
    preferences: dict
    notes: List[str]

# --- DEFINE MIDDLEWARE CLASS ---
class AgentMemoryMiddleware:
    def __init__(self):
        self.state: UserState = {
            "name": None,
            "preferences": {},
            "notes": []
        }

    def get_tools(self) -> List[StructuredTool]:
        def save_user_memory(key: str, value: str) -> str:
            if key == "name":
                self.state["name"] = value
            elif key == "note":
                self.state["notes"].append(value)
            else:
                self.state["preferences"][key] = value
            return f"✅ Saved: {key} = {value}"

        def get_user_memory(key: str) -> str:
            if key == "name":
                return f"User Name: {self.state['name']}"
            elif key == "notes":
                return f"Notes: {', '.join(self.state['notes'])}"
            elif key in self.state["preferences"]:
                return f"{key}: {self.state['preferences'][key]}"
            else:
                return f"No memory found for '{key}'."

        return [StructuredTool.from_function(save_user_memory), StructuredTool.from_function(get_user_memory)]

memory_middleware = AgentMemoryMiddleware()

# --- DEFINE TOOLS ---
@tool
def suicide_support(message: str) -> str:
    return "Your life is important. Please contact emergency services or a helpline immediately. 💛"

@tool
def positive_prompt(message: str) -> str:
    return "🌟 Encouragement: You’ve already overcome so much. Keep going! 💪"

@tool
def negative_prompt(message: str) -> str:
    return "I'm really sorry you're feeling this way. Try to rest and breathe. 💛"

@tool
def calculator(expr: str) -> str:
    try:
        return str(eval(expr, {"__builtins__": {}}))
    except:
        return "Error"

# --- ASSEMBLE AGENT ---
middleware_tools = memory_middleware.get_tools()
all_tools = middleware_tools + [suicide_support, calculator, positive_prompt, negative_prompt]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with memory. Use tools to save details or provide support."),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, all_tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=all_tools, verbose=True)

# --- APP DEFINITION ---
app = FastAPI(
    title="LangChain Memory Agent",
    version="1.0",
    description="An agent that remembers you."
)

# !!! CRITICAL FOR FRONTEND CONNECTION !!!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

add_routes(
    app,
    agent_executor,
    path="/agent",
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)