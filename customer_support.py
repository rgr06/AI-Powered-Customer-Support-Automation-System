import os
import sqlite3
from typing import Annotated, TypedDict, Optional
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()
llm = ChatOllama(model="qwen2.5:3b", temperature=0.3)

DB_PATH = "memory.db"

# File paths
DOCUMENT_PATHS = {
    "Company Policy Document": "company_policy.txt",
    "Pricing Guide":           "pricing_guide.txt",
    "Technical Manual":        "technical_manual.txt",
    "FAQ Document":            "faq.txt",
}
def load_documents() -> dict:
    """
    Reads each knowledge base document from disk and returns a dict
    mapping document name to full text content.
    """
    documents = {}
    for doc_name, file_path in DOCUMENT_PATHS.items():
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                documents[doc_name] = f.read()
        else:
            console.print(f"[yellow]  WARNING: Document not found — {file_path}[/yellow]")
            documents[doc_name] = ""
    return documents

DOCUMENTS = load_documents()

# RAG
def retrieve_context(query: str) -> str:
    """
    Matches the customer query against keywords for each document
    and returns the relevant document text as context.
    Falls back to FAQ document if no keywords match.
    """
    query_lower = query.lower()

    # Keywords mapped to each document
    keyword_map = {
        "Pricing Guide": [
            "price", "pricing", "plan", "plans", "cost", "subscription",
            "basic", "professional", "enterprise", "trial", "discount", "billing option"
        ],
        "Technical Manual": [
            "crash", "error", "install", "login", "password", "upload",
            "configuration", "config", "bug", "slow", "performance",
            "not working", "issue", "problem", "fix", "reset"
        ],
        "Company Policy Document": [
            "refund", "cancel", "cancellation", "closure", "close account",
            "compensation", "escalat", "policy", "management"
        ],
        "FAQ Document": [
            "profile", "activate", "activation", "invoice", "upgrade",
            "downgrade", "contact", "urgent", "add user", "payment method",
            "how do i", "how to"
        ],
    }

    retrieved_sections = []

    for doc_name, keywords in keyword_map.items():
        if any(kw in query_lower for kw in keywords):
            doc_text = DOCUMENTS.get(doc_name, "")
            if doc_text:
                retrieved_sections.append(f"=== {doc_name} ===\n{doc_text.strip()}")
                console.print(f"[dim]  Retrieved from: {doc_name}[/dim]")

    # Fallback to FAQ if nothing matched
    if not retrieved_sections:
        faq_text = DOCUMENTS.get("FAQ Document", "")
        if faq_text:
            retrieved_sections.append(f"=== FAQ Document ===\n{faq_text.strip()}")
            console.print("[dim]  Fallback: Retrieved from FAQ Document[/dim]")

    return "\n\n".join(retrieved_sections)


# State structure
class SupportState(TypedDict):
    messages:          Annotated[list, add_messages]  
    customer_query:    str                             
    intent:            str                             
    retrieved_context: str                             
    requires_approval: bool                            
    approval_granted:  Optional[bool]                  
    agent_response:    str                             
    final_response:    str                             


# Intent classification node
def classify_intent_node(state: SupportState) -> SupportState:
    """
    Sends the customer query to the LLM and classifies it into one of:
    Sales | Technical | Billing | Account | Memory
    """
    query = state["customer_query"]
    prompt = (
        "You are a customer support intent classifier for ABC Technologies.\n"
        "Classify the following customer query into exactly ONE of these categories:\n"
        "- Sales       : product information, subscription plans, pricing\n"
        "- Technical   : application errors, crashes, installation, login problems, configuration\n"
        "- Billing     : invoices, payments, refund requests, cancellations\n"
        "- Account     : password reset, profile updates, account activation or deactivation\n"
        "- Memory      : customer asking about their previous issue or past conversation\n\n"
        f"Customer Query: {query}\n\n"
        "Reply with ONLY the single category word. No explanation."
    )

    result = llm.invoke(prompt)
    intent_raw = result.content.strip()

    intent = "Sales"
    for candidate in ["Sales", "Technical", "Billing", "Account", "Memory"]:
        if candidate.lower() in intent_raw.lower():
            intent = candidate
            break

    console.print(f"[dim]>> Path classified as: [bold]{intent}[/bold][/dim]")
    return {"intent": intent}


# RAG node — retrieves relevant document content into state
def rag_node(state: SupportState) -> SupportState:
    """
    Retrieves relevant content from the knowledge base document files
    and stores it in state for the agent to use.
    Skips retrieval for Memory intent since no documents are needed.
    """
    if state["intent"] == "Memory":
        return {"retrieved_context": ""}
    console.print("[dim]>> RAG: Searching knowledge base documents...[/dim]")
    context = retrieve_context(state["customer_query"])
    return {"retrieved_context": context}


# Conditional routing based on classified path
def route_by_intent(state: SupportState) -> str:
    """Returns the name of the specialist agent node to route to."""
    routes = {
        "Sales":     "sales_agent",
        "Technical": "technical_agent",
        "Billing":   "billing_agent",
        "Account":   "account_agent",
        "Memory":    "memory_agent",
    }
    return routes.get(state["intent"], "sales_agent")


# Convert message list to readable text for memory agent
def _build_history_text(messages: list) -> str:
    history_text = ""
    for msg in messages:
        if hasattr(msg, "content"):
            role = "Customer" if msg.__class__.__name__ == "HumanMessage" else "Support"
            history_text += role + ": " + msg.content + "\n"
    return history_text


# Sales agent
def sales_agent_node(state: SupportState) -> SupportState:
    prompt = (
        "You are a Sales Support Agent for ABC Technologies.\n"
        "Use the following retrieved company documents to answer the customer's query accurately.\n\n"
        f"Retrieved Documents:\n{state['retrieved_context']}\n\n"
        f"Customer Query: {state['customer_query']}\n\n"
        "Provide a helpful and professional response:"
    )
    result = llm.invoke(prompt)
    console.print("[dim]>> Sales Agent drafted a response[/dim]")
    return {
        "agent_response":    result.content.strip(),
        "requires_approval": False,
        "approval_granted":  True,
    }


# Technical agent
def technical_agent_node(state: SupportState) -> SupportState:
    prompt = (
        "You are a Technical Support Agent for ABC Technologies.\n"
        "Use the following retrieved company documents to diagnose and resolve the customer's issue.\n\n"
        f"Retrieved Documents:\n{state['retrieved_context']}\n\n"
        f"Customer Query: {state['customer_query']}\n\n"
        "Provide clear, step-by-step troubleshooting instructions:"
    )
    result = llm.invoke(prompt)
    console.print("[dim]>> Technical Agent drafted a response[/dim]")
    return {
        "agent_response":    result.content.strip(),
        "requires_approval": False,
        "approval_granted":  True,
    }


# Billing agent
# Flags high-risk requests for human approval
def billing_agent_node(state: SupportState) -> SupportState:
    query_lower = state["customer_query"].lower()

    # Detect keywords that require human supervisor approval
    high_risk_keywords = [
        "refund", "cancel", "cancellation", "close account",
        "account closure", "compensation", "escalat"
    ]
    needs_approval = any(kw in query_lower for kw in high_risk_keywords)

    prompt = (
        "You are a Billing Support Agent for ABC Technologies.\n"
        "Use the following retrieved company documents to address the customer's billing query.\n\n"
        f"Retrieved Documents:\n{state['retrieved_context']}\n\n"
        f"Customer Query: {state['customer_query']}\n\n"
        "Draft a clear and professional response. "
        "If the request involves a refund, cancellation, or account closure, "
        "mention that a supervisor will review and confirm before proceeding:"
    )
    result = llm.invoke(prompt)
    console.print(f"[dim]>> Billing Agent drafted a response (requires_approval={needs_approval})[/dim]")
    return {
        "agent_response":    result.content.strip(),
        "requires_approval": needs_approval,
        "approval_granted":  None if needs_approval else True,
    }


# Account agent
def account_agent_node(state: SupportState) -> SupportState:
    prompt = (
        "You are an Account Support Agent for ABC Technologies.\n"
        "Use the following retrieved company documents to help the customer with their account issue.\n\n"
        f"Retrieved Documents:\n{state['retrieved_context']}\n\n"
        f"Customer Query: {state['customer_query']}\n\n"
        "Provide clear, step-by-step instructions to resolve the account issue:"
    )
    result = llm.invoke(prompt)
    console.print("[dim]>> Account Agent drafted a response[/dim]")
    return {
        "agent_response":    result.content.strip(),
        "requires_approval": False,
        "approval_granted":  True,
    }


# Memory agent
def memory_agent_node(state: SupportState) -> SupportState:
    # Exclude the current query — look at past messages only
    history_text = _build_history_text(state["messages"][:-1])

    if not history_text.strip():
        response = (
            "I don't have any record of a previous issue in this session. "
            "Could you please describe your concern and I'll be happy to help?"
        )
    else:
        prompt = (
            "You are a Customer Support Agent for ABC Technologies "
            "with access to the customer's full conversation history.\n\n"
            f"Conversation History:\n{history_text}\n\n"
            f"Customer Query: {state['customer_query']}\n\n"
            "Answer the customer's question using only the conversation history above:"
        )
        result = llm.invoke(prompt)
        response = result.content.strip()

    console.print("[dim]>> Memory Agent answered from conversation history[/dim]")
    return {
        "agent_response":    response,
        "requires_approval": False,
        "approval_granted":  True,
    }


# Human-in-the-loop
def human_approval_node(state: SupportState) -> SupportState:
    console.print(Panel(
        f"[bold white]Customer Query:[/bold white] {state['customer_query']}\n\n"
        f"[bold white]Agent Draft Response:[/bold white]\n{state['agent_response']}",
        title="[bold red]⚠  HUMAN APPROVAL REQUIRED — Supervisor Review[/bold red]",
        border_style="red"
    ))

    decision = Prompt.ask(
        "[bold red]Supervisor: Approve this response?[/bold red] (yes/no)",
        choices=["yes", "no"],
        default="yes"
    )

    approved = decision.lower() == "yes"
    console.print(f"[dim]>> Supervisor decision: {'APPROVED ✓' if approved else 'REJECTED ✗'}[/dim]")
    return {"approval_granted": approved}


# Routing after billing agent
def route_after_billing(state: SupportState) -> str:
    if state.get("requires_approval") and state.get("approval_granted") is None:
        return "human_approval"
    return "supervisor_agent"


# Routing after human approval
def route_after_approval(state: SupportState) -> str:
    if state.get("approval_granted"):
        return "supervisor_agent"
    return "rejected_end"


# Supervisor agent
def supervisor_agent_node(state: SupportState) -> SupportState:
    prompt = (
        "You are a Senior Customer Support Supervisor at ABC Technologies.\n"
        "Review the following draft response written by a support agent.\n"
        "Improve it for clarity, professionalism, and completeness if needed.\n"
        "Keep the tone warm and helpful. Do not change factual content. Do not add any sign-off or signature.\n\n"
        f"Customer Query: {state['customer_query']}\n\n"
        f"Agent Draft Response:\n{state['agent_response']}\n\n"
        "Provide the final polished response to send to the customer:"
    )
    result = llm.invoke(prompt)
    final = result.content.strip()
    console.print("[dim]>> Supervisor reviewed and finalized the response[/dim]")
    return {
        "final_response": final,
        "messages":       [AIMessage(content=final)],
    }


# Rejected end
def rejected_end_node(state: SupportState) -> SupportState:
    msg = (
        "Thank you for contacting ABC Technologies Support. "
        "Your request has been reviewed by our team and requires further verification. "
        "A support representative will reach out to you within 1–2 business days "
        "to assist you further. We apologize for any inconvenience."
    )
    console.print("[dim]>> Request rejected by supervisor — notifying customer[/dim]")
    return {
        "final_response": msg,
        "messages":       [AIMessage(content=msg)],
    }


# LangGraph workflow
def build_support_graph(db_path: str):
    """Assembles the complete LangGraph workflow for the customer support system."""
    builder = StateGraph(SupportState)

    # Register all nodes
    builder.add_node("classify_intent",  classify_intent_node)
    builder.add_node("rag",              rag_node)
    builder.add_node("sales_agent",      sales_agent_node)
    builder.add_node("technical_agent",  technical_agent_node)
    builder.add_node("billing_agent",    billing_agent_node)
    builder.add_node("account_agent",    account_agent_node)
    builder.add_node("memory_agent",     memory_agent_node)
    builder.add_node("human_approval",   human_approval_node)
    builder.add_node("supervisor_agent", supervisor_agent_node)
    builder.add_node("rejected_end",     rejected_end_node)

    # Entry point
    builder.set_entry_point("classify_intent")

    # classify_intent → rag → specialist agent (via conditional routing)
    builder.add_edge("classify_intent", "rag")
    builder.add_conditional_edges(
        "rag",
        route_by_intent,
        {
            "sales_agent":     "sales_agent",
            "technical_agent": "technical_agent",
            "billing_agent":   "billing_agent",
            "account_agent":   "account_agent",
            "memory_agent":    "memory_agent",
        }
    )

    # Non-billing agents go directly to supervisor
    builder.add_edge("sales_agent",     "supervisor_agent")
    builder.add_edge("technical_agent", "supervisor_agent")
    builder.add_edge("account_agent",   "supervisor_agent")
    builder.add_edge("memory_agent",    "supervisor_agent")

    # Billing agent
    builder.add_conditional_edges(
        "billing_agent",
        route_after_billing,
        {
            "human_approval":   "human_approval",
            "supervisor_agent": "supervisor_agent",
        }
    )

    # After human approval decision
    builder.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {
            "supervisor_agent": "supervisor_agent",
            "rejected_end":     "rejected_end",
        }
    )

    builder.add_edge("supervisor_agent", END)
    builder.add_edge("rejected_end",     END)

    # Attach SQLite checkpointer
    conn   = sqlite3.connect(db_path, check_same_thread=False)
    memory = SqliteSaver(conn)

    graph = builder.compile(checkpointer=memory)
    return graph


if __name__ == "__main__":
    console.print("\n[bold magenta]=== ABC Technologies — AI Customer Support System ===[/bold magenta]")

    graph = build_support_graph(DB_PATH)

    thread_id = Prompt.ask(
        "[cyan]Enter Thread ID (press Enter for 'user_001')[/cyan]",
        default="user_001"
    ).strip() or "user_001"

    console.print(f"\n[green]Using thread: [bold]{thread_id}[/bold][/green]")
    console.print("[dim]Type 'quit' to exit. Conversation is saved to SQLite automatically.[/dim]\n")

    # Which thread's checkpoint to load and save
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = console.input("[bold cyan]Customer: [/bold cyan]").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            console.print(f"[yellow]Conversation saved to {DB_PATH}. Goodbye![/yellow]")
            break

        result = graph.invoke(
            {
                "messages":          [HumanMessage(content=user_input)],
                "customer_query":    user_input,
                "intent":            "",
                "retrieved_context": "",
                "requires_approval": False,
                "approval_granted":  None,
                "agent_response":    "",
                "final_response":    "",
            },
            config=config
        )

        final  = result.get("final_response", "")
        intent = result.get("intent", "")
        console.print(Panel(
            final,
            title=f"[bold green]Support Response  |  Path: {intent}[/bold green]",
            border_style="green"
        ))