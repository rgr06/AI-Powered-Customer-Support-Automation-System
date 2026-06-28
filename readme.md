# Assignment 2 — AI-Powered Customer Support Automation System

## Overview

This assignment implements an AI-Powered Customer Support Automation System for ABC Technologies using LangGraph. The system accepts customer queries, classifies the intent, routes the query to the appropriate support department, retrieves relevant information from company documents, maintains conversation memory using SQLite, and escalates high-risk requests to a human supervisor for approval before sending the final response.

---

## System Workflow

1. Customer submits a query
2. Intent Classification node categorizes the query into Sales, Technical, Billing, Account, or Memory
3. RAG node retrieves relevant content from the knowledge base documents
4. Query is routed to the appropriate specialist agent based on intent
5. If the request involves a refund, cancellation, or account closure, it is flagged for human supervisor approval
6. Supervisor agent reviews and polishes the response
7. Final response is sent to the customer
8. Conversation is saved to SQLite memory for future reference

---

## Support Departments

| Department | Handles |
|---|---|
| Sales | Pricing plans, product information, subscriptions |
| Technical | Application errors, crashes, login issues, installation |
| Billing | Invoices, payments, refund requests, cancellations |
| Account | Password reset, profile updates, account activation |
| Memory | Recalls previous customer interactions from history |

---

## Knowledge Base Documents

The system retrieves information from the following documents:

- `company_policy.txt` — Refund policy, cancellation, account closure, compensation rules
- `pricing_guide.txt` — Available plans, billing options, free trial details
- `technical_manual.txt` — Troubleshooting steps for login, crashes, installation, configuration
- `faq.txt` — Frequently asked questions covering all departments

---

## Human-in-the-Loop

The following request types require human supervisor approval before a response is sent:

- Refund requests
- Subscription cancellation
- Account closure
- Compensation requests
- Escalation to management

The system pauses at the approval node and waits for the supervisor to type `yes` or `no` before continuing.

---

## SQLite Memory

Conversation history is stored in `memory.db` using LangGraph's `SqliteSaver`. Each customer session is identified by a `thread_id`. This allows the system to recall previous interactions when the customer asks questions like "What was my previous issue?"

---

## Files Included

```
customer_support.py       — Main source code
company_policy.txt        — Knowledge base document
pricing_guide.txt         — Knowledge base document
technical_manual.txt      — Knowledge base document
faq.txt                   — Knowledge base document
memory.db                 — SQLite memory database (auto-created on first run)
README.md                 — This file
```

---

## Requirements

```
pip install langchain-ollama langgraph rich
```

Ollama must be running locally with the `qwen2.5:3b` model:

```
ollama pull qwen2.5:3b
ollama serve
```

---

## How to Run

1. Place all files in the same folder
2. Install the required packages
3. Start Ollama with the qwen2.5:3b model
4. Run the script:

```
python customer_support.py
```

5. Enter a Thread ID when prompted (or press Enter for default `user_001`)
6. Type your customer query and press Enter
7. Type `quit` to exit

---

## Sample Queries to Demonstrate

| # | Query | Expected Path |
|---|---|---|
| 1 | What are the pricing plans available for your software? | Sales |
| 2 | I forgot my account password. | Account |
| 3 | My application crashes whenever I upload a file. | Technical |
| 4 | I need a refund for my annual subscription. | Billing — Human Approval |
| 5 | What was my previous support issue? | Memory |