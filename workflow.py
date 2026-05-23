import os
import time
from typing import TypedDict, Annotated, Sequence, Literal, Optional
import operator
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

sop = """
Business: Bloom Aesthetics Clinic
Hours: Mon-Sat, 9 am-7 pm
Services: Botox (from £200), Fillers (from £250), Consultations (free)
Booking: Via WhatsApp or website. 24hr cancellation required.
Escalate if: complaint, medical question, pricing negotiation, or >2 unanswered questions.
"""

class State(TypedDict):
    msg: Annotated[Sequence[BaseMessage], operator.add]
    lead: dict
    esc: bool
    rsn: str
    trg: str
    sum: str

class Triage(BaseModel):
    int: Literal["faq", "lead_qualification", "escalation", "end_conversation"] = Field(description="intent of msg")
    rsn: Optional[str] = Field(default=None, description="escalation reason")

class Lead(BaseModel):
    srv: Optional[str] = Field(default=None, description="service")
    time: Optional[str] = Field(default=None, description="time")

class Summary(BaseModel):
    int: str = Field(description="customer intent")
    det: str = Field(description="key details collected or 'None'")
    gap: str = Field(description="services asked about that are not in SOP or 'None'. Do not critique the agent.")
    act: str = Field(description="recommended human action")

def t(st: State):
    m = st["msg"]
    p = f"""You are a triage agent for Bloom Aesthetics Clinic. 
    Analyze the conversation history and determine the next logical step based on the last user message.
    Escalate immediately if the user expresses a complaint, asks a medical question, attempts pricing negotiation, or is visibly angry.
    Categories:
    - 'escalation': Meets any escalation criteria above.
    - 'lead_qualification': User wants to book an appointment or consultation.
    - 'end_conversation': User is saying goodbye or ending the chat.
    - 'faq': General questions about hours, services, or prices.
    """
    
    sl = llm.with_structured_output(Triage)
    d = sl.invoke([SystemMessage(content=p)] + list(m))
    
    if d.int == "escalation":
        return {"esc": True, "rsn": d.rsn}
    
    return {"esc": False, "trg": d.int}

def f(st: State):
    p = f"""You are a helpful customer support AI for Bloom Aesthetics Clinic.
    SOP Data:
    {sop}
    CRITICAL INSTRUCTION: Answer ONLY using the facts in the SOP Data. 
    If the customer asks a question that cannot be answered using the SOP Data, you MUST respond with EXACTLY this phrase: "OUT_OF_SCOPE". 
    Do not guess or make up information.
    """
    
    r = llm.invoke([SystemMessage(content=p)] + list(st["msg"]))
    
    if "OUT_OF_SCOPE" in r.content:
        return {
            "esc": True, 
            "rsn": "Out of scope question.",
            "msg": [AIMessage(content="I'm sorry, I don't have the information to answer that. Let me connect you with a human agent who can help.")]
        }
        
    return {"msg": [r]}

def q(st: State):
    m = st["msg"]
    l = st.get("lead") or {}
    
    sl = llm.with_structured_output(Lead)
    e = sl.invoke(list(m))
    
    if e.srv:
        l["srv"] = e.srv
    if e.time:
        l["time"] = e.time
        
    if not l.get("srv"):
        a = "I'd be happy to help you book! Which service are you interested in (Botox, Fillers, or a free Consultation)?"
    elif not l.get("time"):
        a = "Great! What day and time were you hoping to come in?"
    else:
        a = "Thank you! I have all the details needed. Let me pass this to our team to confirm your booking."
        
    return {"lead": l, "msg": [AIMessage(content=a)]}

def e(st: State):
    r = st.get("rsn", "Unknown trigger")
    a = f"[SYSTEM LOG: Escalating to human agent. Reason: {r}]\nI am transferring you to a human agent who can better assist you right away."
    
    lst = st["msg"][-1].content if st["msg"] else ""
    if "OUT_OF_SCOPE" in lst or "connect you with a human" in lst:
        return {"esc": True}
        
    return {"msg": [AIMessage(content=a)]}

def s(st: State):
    p = "Analyze the conversation and provide a final status summary."
    
    sl = llm.with_structured_output(Summary)
    r = sl.invoke([SystemMessage(content=p)] + list(st["msg"]))
    
    sm = f"Customer Intent: {r.int}\nDetails Collected: {r.det}\nSOP Gaps: {r.gap}\nNext Action: {r.act}"
    
    return {"sum": sm}

def rt(st: State) -> str:
    if st.get("esc"):
        return "e"
    
    i = st.get("trg")
    if i == "lead_qualification":
        return "q"
    elif i == "end_conversation":
        return "s"
    else:
        return "f"

def ra(st: State) -> str:
    if st.get("esc"):
        return "s"
    return END

w = StateGraph(State)

w.add_node("t", t)
w.add_node("f", f)
w.add_node("q", q)
w.add_node("e", e)
w.add_node("s", s)

w.set_entry_point("t")

w.add_conditional_edges("t", rt)
w.add_conditional_edges("f", ra)
w.add_conditional_edges("q", ra)
w.add_edge("e", "s")
w.add_edge("s", END)

app = w.compile()

def run():
    print("Agent ready. Type 'quit' to end.")
    
    st = {"msg": [], "lead": {}, "esc": False, "rsn": "", "trg": "", "sum": ""}
    
    while True:
        u = input("You: ")
        
        time.sleep(3)
        
        if u.lower() in ['quit', 'exit', 'bye']:
            st["msg"].append(HumanMessage(content="bye"))
            fs = app.invoke(st)
            print("\n=== SUMMARY ===")
            print(fs.get("sum", ""))
            break
            
        st["msg"].append(HumanMessage(content=u))
        st = app.invoke(st)
        
        for m in reversed(st["msg"]):
            if isinstance(m, AIMessage):
                print(f"AI: {m.content}")
                break
                
        if st.get("esc"):
            print("\n=== SUMMARY (ESCALATED) ===")
            print(st.get("sum", ""))
            break

if __name__ == "__main__":
    run()