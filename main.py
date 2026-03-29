import os
import warnings
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
from typing import Literal
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

router_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
main_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

try:
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
except Exception:
    retriever = None

retrieval_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful company assistant. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.\n\nContext: {context}"),
    ("human", "{input}")
])

if retriever:
    rag_chain = (
        {"context": retriever, "input": RunnablePassthrough()}
        | retrieval_prompt
        | main_model
        | StrOutputParser()
    )
else:
    rag_chain = None

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool
def lookup_employee_salary(employee_name: str) -> str:
    """Takes an employee name and simulates looking up their salary securely."""
    db = {"alice": "$120,000", "bob": "$95,000"}
    name = employee_name.lower().strip()
    return f"{employee_name.capitalize()}'s salary is {db[name]}." if name in db else "Employee not found."

tools = [multiply, lookup_employee_salary]
complex_agent = create_agent(main_model, tools=tools)

class RouteQuery(BaseModel):
    """Route a user query to the most relevant pipeline."""
    datasource: Literal["SIMPLE", "COMPLEX"] = Field(
        ...,
        description="Classify whether question is 'SIMPLE' (general text retrieval) or 'COMPLEX' query requiring multi-step reasoning/tools."
    )

structured_router = router_model.with_structured_output(RouteQuery)

routing_prompt = ChatPromptTemplate.from_messages([
    ("system", "- Route to 'SIMPLE' if the question is about basic company policies.\n- Route to 'COMPLEX' if it requires math, specific data lookups from tools, or multi-step reasoning.\nIf in doubt, default to 'SIMPLE'."),
    ("human", "{question}")
])

router_chain = routing_prompt | structured_router

def process_query(question: str):
    if not rag_chain:
        return "Database unavailable."
        
    decision = router_chain.invoke({"question": question}).datasource
    
    if decision == "SIMPLE":
        return rag_chain.invoke(question)
    else:
        result = complex_agent.invoke({"messages": [("user", question)]})
        return result["messages"][-1].content


if __name__ == "__main__":
    test_questions = [
        "What is the company dress code policy?",
        "How much paid annual leave do I have?",
        "Can you lookup the salary of Alice?",
        "What is 20 multiplied by 54?",
    ]
    
    for q in test_questions:
        try:
            print(f"Q: {q}")
            print(f"A: {process_query(q)}\n")
        except Exception as e:
            print(f"Error: {e}")
