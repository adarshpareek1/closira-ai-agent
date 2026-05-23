# Closira AI Support Agent

An AI-powered customer communication workflow built for small and medium businesses (SMBs). This project uses LangGraph and Google's Gemini 2.5 Flash to handle inbound inquiries, answer FAQs based strictly on a provided SOP, extract lead information, and intelligently escalate complex or sensitive issues to human agents.

## Setup Instructions

1. Clone this repository.
2. Create and activate a virtual environment:
   `python -m venv venv`
   `source venv/bin/activate` (Mac/Linux) OR `venv\Scripts\activate` (Windows)
3. Install the dependencies:
   `pip install -r requirements.txt`
4. Create a `.env` file in the root directory and add your Google Gemini API key:
   `GOOGLE_API_KEY=your_api_key_here`

## How to Run the Workflow

Run the main Python script to launch the interactive CLI:
`python workflow.py`

Type your messages in the terminal. To end the session and view the final generated structured summary, type `quit`, `exit`, or `bye`.

## Dependencies
* `langchain-google-genai`: For LLM orchestration and structured output parsing.
* `langgraph`: For state machine routing and cyclic conversation memory.
* `pydantic`: For enforcing strict schema generation during intent triage and lead extraction.
* `python-dotenv`: For secure environment variable management.

## Trade-offs and Known Limitations
* **In-Memory SOP Context:** The current architecture injects the entire SOP directly into the system prompt. This guarantees 100% deterministic accuracy for small businesses. However, for a massive enterprise with thousands of procedures, this would consume too many tokens. At scale, this would need to be replaced with a Vector Database for Retrieval-Augmented Generation (RAG).
* **Latency vs. Accuracy:** The workflow uses a multi-agent routing approach (separating intent classification from response generation). While this slightly increases response latency by requiring two API calls per turn, it vastly improves safety and ensures strict escalation adherence.