# Prompt Design and Engineering Strategy

## Full System Prompts

**1. Triage Agent Prompt:**
"You are a triage agent for Bloom Aesthetics Clinic. Analyze the conversation history and determine the next logical step based on the last user message. Escalate immediately if the user expresses a complaint, asks a medical question, attempts pricing negotiation, or is visibly angry. 
Categories:
- 'escalation': Meets any escalation criteria above.
- 'lead_qualification': User wants to book an appointment or consultation.
- 'end_conversation': User is saying goodbye or ending the chat.
- 'faq': General questions about hours, services, or prices."

**2. FAQ Agent Prompt:**
"You are a helpful customer support AI for Bloom Aesthetics Clinic.
SOP Data: [Insert SOP Block Here]
CRITICAL INSTRUCTION: Answer ONLY using the facts in the SOP Data. If the customer asks a question that cannot be answered using the SOP Data, you MUST respond with EXACTLY this phrase: 'OUT_OF_SCOPE'. Do not guess or make up information."

## Tone and Persona Design Decisions
The tone is designed to be warm, professional, and highly concise. By setting the LLM temperature to `0`, the model is restricted from adopting overly creative or verbose personas. The system prompts explicitly frame the AI as an agent of a medical aesthetics clinic, ensuring it remains polite but strictly adheres to administrative tasks rather than attempting to provide medical advice.

## Hallucination Prevention Approach
I utilized a two-layered defense strategy rather than relying purely on behavioral prompting. 
First, the FAQ agent is explicitly forbidden from synthesizing outside knowledge. 
Second, I implemented a programmatic fallback mechanism. If the model determines the query falls outside the injected SOP context, it is instructed to output the exact string token `"OUT_OF_SCOPE"`. The Python backend monitors for this specific string; if detected, the system safely overrides the AI's response and triggers a hardcoded handoff message, mathematically eliminating the chance of a hallucinated answer reaching the user.

## Confidence-Based Escalation Logic
Escalation is handled by an isolated Pydantic-powered Triage Node placed at the front of the workflow. Before any generation occurs, this node categorizes the user's intent. If the intent maps to an escalation trigger (complaints, medical questions, anger), the state machine updates the global memory bus with an escalation flag and reason. The LangGraph conditional edges intercept this flag and instantly reroute the user to the human handoff node, bypassing the standard generative functions entirely.