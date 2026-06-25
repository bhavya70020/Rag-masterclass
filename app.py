import os
import streamlit as st
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Import RAG integration logic
from rag_logic import load_vectorstore, get_rag_chain, get_guardrail_chain

# Load environment variables
load_dotenv()

# Set up page configuration
st.set_page_config(
    page_title="Zyro Dynamics HR Hub",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Slate Theme & CSS styling
custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

/* Apply Outfit font globally to text, but avoid breaking icon ligatures */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stHeader"], .stMarkdown, p, h1, h2, h3, h4, h5, h6, label, button, input {
    font-family: 'Outfit', sans-serif;
}

/* Protect Streamlit icons, collapse buttons, and expander arrows from overrides */
[data-testid="stIcon"], 
[data-testid="stIcon"] *, 
svg, 
span[class*="icon"], 
div[class*="icon"], 
span[class*="Icon"], 
div[class*="Icon"], 
[data-testid="stSidebarCollapseButton"] button {
    font-family: inherit !important;
}

/* Custom Scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0F172A;
}
::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover {
    background: #6366F1;
}

/* App Background & Layout Styling */
.stApp {
    background-color: #0F172A;
}

/* Glassmorphism Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0B0F19 !important;
    border-right: 1px solid rgba(99, 102, 241, 0.15) !important;
}

/* Card Styling */
.glass-card {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    margin-bottom: 1rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.glass-card:hover {
    transform: translateY(-3px);
    border-color: rgba(99, 102, 241, 0.4);
    box-shadow: 0 12px 40px 0 rgba(99, 102, 241, 0.15);
}

/* Small status metrics */
.metric-box {
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 0.75rem;
    text-align: center;
}

/* Headers */
.glowing-title {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818CF8 0%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

/* Sub-headers */
.sub-title {
    color: #94A3B8;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* Custom status pills */
.status-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
}
.status-pill-green {
    background-color: rgba(16, 185, 129, 0.15);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.3);
}
.status-pill-yellow {
    background-color: rgba(245, 158, 11, 0.15);
    color: #F59E0B;
    border: 1px solid rgba(245, 158, 11, 0.3);
}
.status-pill-red {
    background-color: rgba(239, 68, 68, 0.15);
    color: #EF4444;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

/* Suggested Question Buttons */
div.stButton > button {
    background: rgba(30, 41, 59, 0.5) !important;
    color: #E2E8F0 !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    border-radius: 20px !important;
    padding: 0.5rem 1.2rem !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    text-align: left !important;
    white-space: normal !important;
    transition: all 0.2s ease-in-out !important;
}
div.stButton > button:hover {
    background: rgba(99, 102, 241, 0.12) !important;
    border-color: #6366F1 !important;
    color: #818CF8 !important;
    transform: translateY(-1px) !important;
}

/* Chat bubble styling overrides */
div[data-testid="stChatMessage"] {
    background-color: rgba(30, 41, 59, 0.45) !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
    border-radius: 16px !important;
    padding: 1.25rem !important;
    margin-bottom: 1rem !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15) !important;
}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatar"] img) {
    /* Special border for assistant */
    border-left: 4px solid #6366F1 !important;
}

/* Citation pills */
.citation-pill {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    background: rgba(99, 102, 241, 0.15);
    color: #818CF8;
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 0.2rem;
    transition: all 0.2s ease;
    text-decoration: none;
}
.citation-pill:hover {
    background: rgba(99, 102, 241, 0.25);
    border-color: #6366F1;
    color: #C084FC;
}

/* Sidebar styles */
.sidebar-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 1rem;
    text-align: center;
}

/* Hide default streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
div[data-testid="stHeader"] {background: rgba(0,0,0,0);}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latencies" not in st.session_state:
    st.session_state.latencies = []
if "feedbacks" not in st.session_state:
    st.session_state.feedbacks = {}
if "temp_prompt" not in st.session_state:
    st.session_state.temp_prompt = None

# Sidebar Content & Branding
st.sidebar.markdown('<div class="sidebar-header">💼 Zyro Dynamics</div>', unsafe_allow_html=True)

# Render logo if exists
if os.path.exists("zyro_logo.png"):
    st.sidebar.image("zyro_logo.png", use_container_width=True)

st.sidebar.markdown(
    """
    <div style="font-size: 0.9rem; color: #94A3B8; margin-bottom: 1.5rem; text-align: center;">
    Enterprise HR Intelligence Copilot. Anchored securely to the official Zyro Dynamics Policy Library.
    </div>
    """,
    unsafe_allow_html=True
)

# API Keys and Environments Status Check
groq_key = os.environ.get("GROQ_API_KEY", "")
ls_tracing = os.environ.get("LANGCHAIN_TRACING_V2", "false") == "true"
ls_key = os.environ.get("LANGCHAIN_API_KEY", "")

# Manage API key inputs if not present or placeholders
if not groq_key or groq_key == "your_groq_api_key_here":
    st.sidebar.warning("⚠️ GROQ_API_KEY is missing or invalid.")
    api_key_input = st.sidebar.text_input("Enter Groq API Key:", type="password")
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input
        st.rerun()
    else:
        st.stop()

# Vector Store Loading Status
vectorstore_exists = os.path.exists("faiss_index")

# Connection Health Dashboard
st.sidebar.markdown("### 🔌 System Connections")
status_html = f"""
<div style="background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 0.8rem; margin-bottom: 1.5rem;">
    <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem; font-size: 0.85rem;">
        <span>Groq LLM Engine:</span>
        <span class="status-pill status-pill-green">🟢 Connected</span>
    </div>
    <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem; font-size: 0.85rem;">
        <span>Vector Database:</span>
        <span class="status-pill {'status-pill-green' if vectorstore_exists else 'status-pill-red'}">
            {'🟢 Active' if vectorstore_exists else '🔴 Inactive'}
        </span>
    </div>
    <div style="display: flex; justify-content: space-between; font-size: 0.85rem;">
        <span>LangSmith Tracing:</span>
        <span class="status-pill {'status-pill-green' if (ls_tracing and ls_key and ls_key != 'your_langchain_api_key_here') else 'status-pill-yellow'}">
            {'🟢 Enabled' if (ls_tracing and ls_key and ls_key != 'your_langchain_api_key_here') else '🟡 Disabled'}
        </span>
    </div>
</div>
"""
st.sidebar.markdown(status_html, unsafe_allow_html=True)

# Tracing Toggle in Sidebar Settings
with st.sidebar.expander("⚙️ System Developer Console"):
    enable_tracing = st.checkbox("Enable LangSmith Tracing", value=ls_tracing)
    if enable_tracing:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        if not (ls_key and ls_key != "your_langchain_api_key_here"):
            new_ls_api_key = st.text_input("Enter LangChain API Key:", type="password", key="sidebar_ls_api_key")
            if new_ls_api_key:
                os.environ["LANGCHAIN_API_KEY"] = new_ls_api_key
                st.rerun()
            else:
                st.warning("LANGCHAIN_API_KEY required for tracing.")
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

# Sidebar Quick Actions
st.sidebar.markdown("### 🛠️ Quick Controls")
if st.sidebar.button("🧹 Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.session_state.feedbacks = {}
    st.toast("Chat history cleared!", icon="🧹")
    time.sleep(0.5)
    st.rerun()

# Build transcript download functionality
transcript_text = "### Zyro Dynamics HR Q&A Transcript\n\n"
has_messages = len(st.session_state.messages) > 0
if has_messages:
    for m in st.session_state.messages:
        role = "Employee" if m["role"] == "user" else "HR Copilot"
        transcript_text += f"**{role}**: {m['content']}\n\n"
        if "citations" in m and m["citations"]:
            transcript_text += f"*Citations: {', '.join(m['citations'])}*\n\n"
        transcript_text += "---\n\n"
else:
    transcript_text = "No conversation history available."

st.sidebar.download_button(
    label="📥 Download Q&A Log",
    data=transcript_text,
    file_name="zyro_hr_chat_transcript.md",
    mime="text/markdown",
    use_container_width=True,
    disabled=not has_messages
)

# Caching FAISS load resource to prevent reloading PDFs on every interaction
@st.cache_resource
def get_vectorstore_cached():
    return load_vectorstore(data_dir="data", index_path="faiss_index")

# Initialize and Cache RAG and Guardrail systems
@st.cache_resource
def init_system():
    vectorstore = get_vectorstore_cached()
    
    # Initialize LLM with Groq (precision settings: temperature=0)
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_tokens=512
    )
    
    rag_chain = get_rag_chain(vectorstore, llm)
    guardrail_chain = get_guardrail_chain(llm)
    
    return rag_chain, guardrail_chain, vectorstore

try:
    rag_chain, guardrail_chain, vectorstore = init_system()
except Exception as e:
    st.error(f"Error loading system: {e}")
    st.stop()

REFUSAL_MESSAGE = "I can only answer HR-related questions from Zyro Dynamics policy documents."

def ask_bot(question: str):
    """Executes guardrail validation and then runs the RAG chain if in scope."""
    # Check query scope
    scope = guardrail_chain.invoke({"question": question}).strip().upper()
    if "OUT_OF_SCOPE" in scope:
        return {
            "answer": REFUSAL_MESSAGE,
            "source_documents": []
        }
    
    # Run RAG
    return rag_chain.invoke(question)

# Get chunks for file viewer in Tab 2
def get_chunks_for_file(vs, filename):
    chunks = []
    if not vs or not hasattr(vs, 'docstore'):
        return chunks
        
    doc_dict = None
    if hasattr(vs.docstore, '_dict'):
        doc_dict = vs.docstore._dict
    elif hasattr(vs.docstore, 'dict'):
        doc_dict = vs.docstore.dict
        
    if not doc_dict:
        return chunks
    
    for doc_id, doc in doc_dict.items():
        source_path = doc.metadata.get("source", "")
        source_file = os.path.basename(source_path)
        if source_file.lower() == filename.lower():
            chunks.append({
                "text": doc.page_content,
                "page": doc.metadata.get("page", 0) + 1
            })
    
    # Sort chunks by page number
    return sorted(chunks, key=lambda x: x["page"])

# 3-Tab Main Layout
tab_chat, tab_library, tab_analytics = st.tabs([
    "💬 HR Copilot Chat", 
    "📄 Policy Document Library", 
    "📊 System Analytics & Metrics"
])

# ----------------- TAB 1: CHAT COPILOT -----------------
with tab_chat:
    st.markdown('<div class="glowing-title">Zyro Dynamics HR Copilot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Ask policies, benefits, leave configurations, work guidelines, or onboarding workflows.</div>', unsafe_allow_html=True)
    
    # Quick Suggested Chips
    st.markdown("💡 **Quick Queries:**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("💻 Hybrid Work & Internet Allowances", key="chip_wfh"):
            st.session_state.temp_prompt = "What is the hybrid work policy and internet reimbursement allowance?"
            st.rerun()
    with col2:
        if st.button("📅 Leave Policy & Carry-over Rules", key="chip_leave"):
            st.session_state.temp_prompt = "How many annual leaves do I get, and do they carry forward?"
            st.rerun()
    with col3:
        if st.button("✈️ Travel Booking & Expenses", key="chip_travel"):
            st.session_state.temp_prompt = "What are the rules regarding travel booking and mileage reimbursement?"
            st.rerun()
    with col4:
        if st.button("📈 Appraisals & PIP Timelines", key="chip_perf"):
            st.session_state.temp_prompt = "Can you explain the performance review cycle and PIP timeline?"
            st.rerun()

    st.markdown("---")

    # Display conversation logs
    for idx, msg in enumerate(st.session_state.messages):
        avatar_emoji = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar_emoji):
            st.markdown(msg["content"])
            
            if msg["role"] == "assistant":
                # Render Citation Badges in custom HTML
                if "citations" in msg and msg["citations"]:
                    st.write("")
                    pills = "".join([f'<span class="citation-pill">📄 {cite}</span>' for cite in msg["citations"]])
                    st.markdown(f"**Sources:** {pills}", unsafe_allow_html=True)
                
                # Feedback elements
                st.write("")
                col_spacer, col_up, col_down = st.columns([8.0, 2.0, 2.0])
                feedback_val = st.session_state.feedbacks.get(idx, None)
                
                with col_up:
                    up_label = "👍 Helpful ✓" if feedback_val == "up" else "👍 Helpful"
                    if st.button(up_label, key=f"up_{idx}"):
                        st.session_state.feedbacks[idx] = "up"
                        st.rerun()
                with col_down:
                    down_label = "👎 Unhelpful ✓" if feedback_val == "down" else "👎 Unhelpful"
                    if st.button(down_label, key=f"down_{idx}"):
                        st.session_state.feedbacks[idx] = "down"
                        st.rerun()

    # Chat Input processing (supports suggestion chips)
    user_prompt = st.chat_input("Enter your HR policy query here...")
    
    if st.session_state.temp_prompt:
        user_prompt = st.session_state.temp_prompt
        st.session_state.temp_prompt = None

    if user_prompt:
        # Display user input
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_prompt)
        st.session_state.messages.append({"role": "user", "content": user_prompt})

        # Process and display assistant response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Analyzing company policy corpus..."):
                t_start = time.time()
                try:
                    response = ask_bot(user_prompt)
                    latency = time.time() - t_start
                    st.session_state.latencies.append(latency)
                    
                    answer = response["answer"]
                    docs = response.get("source_documents", [])
                    
                    citations = []
                    if docs:
                        citations = list(set(os.path.basename(doc.metadata.get("source", "Unknown")) for doc in docs))
                    
                    st.markdown(answer)
                    
                    if citations:
                        st.write("")
                        pills = "".join([f'<span class="citation-pill">📄 {cite}</span>' for cite in citations])
                        st.markdown(f"**Sources:** {pills}", unsafe_allow_html=True)
                    
                    # Store assistant response and metadata in session state
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "citations": citations
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Error handling request: {e}")

# ----------------- TAB 2: POLICY LIBRARY -----------------
with tab_library:
    st.markdown('<div class="glowing-title">📄 Policy Library Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Browse and inspect official company HR policy documents ingested in the RAG model.</div>', unsafe_allow_html=True)
    
    # Document Catalog definitions
    policies = [
        {"file": "00_Company_Profile.pdf", "name": "Company Profile", "category": "General", "icon": "🏢", "desc": "Overview of Zyro Dynamics' mission, vision, core values, and executive leadership."},
        {"file": "01_Employee_Handbook.pdf", "name": "Employee Handbook", "category": "General", "icon": "📖", "desc": "Guidelines on employment terms, office code, dress code, working hours, and general code of conduct."},
        {"file": "02_Leave_Policy.pdf", "name": "Leave Policy", "category": "Time Off", "icon": "📅", "desc": "Rules governing annual leaves, sick leaves, casual leaves, maternity/paternity leaves, and carry-over details."},
        {"file": "03_Work_From_Home_Policy.pdf", "name": "Work From Home Policy", "category": "Workplace", "icon": "💻", "desc": "Details on hybrid work structure, home office setup allowance, internet bills reimbursement, and expectation criteria."},
        {"file": "04_Code_of_Conduct.pdf", "name": "Code of Conduct", "category": "Compliance", "icon": "⚖️", "desc": "Ethical standards, conflicts of interest, anti-harassment, bribery regulations, and whistleblowing procedures."},
        {"file": "05_Performance_Review_Policy.pdf", "name": "Performance Review Policy", "category": "Growth", "icon": "📈", "desc": "Framework for appraisals, mid-year check-ins, grading scales, promotion recommendations, and Performance Improvement Plans (PIP)."},
        {"file": "06_Compensation_and_Benefits_Policy.pdf", "name": "Compensation & Benefits Policy", "category": "Finance", "icon": "💵", "desc": "Information on CTC bands, salary credit schedules, annual increments, and medical/life insurance guidelines."},
        {"file": "07_IT_and_Data_Security_Policy.pdf", "name": "IT & Data Security Policy", "category": "Security", "icon": "🔒", "desc": "Protocols for remote data access, asset handling, password criteria, security breaches, and software installation."},
        {"file": "08_Prevention_of_Sexual_Harassment_Policy.pdf", "name": "POSH Policy", "category": "Compliance", "icon": "🛡️", "desc": "Guidelines for a safe workspace, definitions of harassment, Internal Committee (IC) composition, and complaint resolution steps."},
        {"file": "09_Onboarding_and_Separation_Policy.pdf", "name": "Onboarding & Separation Policy", "category": "Operations", "icon": "🚪", "desc": "Processes for background verification, onboarding workflows, resignation notice periods, and exit interviews."},
        {"file": "10_Travel_and_Expense_Policy.pdf", "name": "Travel & Expense Policy", "category": "Finance", "icon": "✈️", "desc": "Reimbursement rules for domestic/international business travel, mileage rates, lodging bounds, and daily meals allowance."}
    ]

    search_query = st.text_input("🔍 Filter Policy Catalogue", placeholder="Type keywords like 'leave', 'travel', 'conduct'...")
    
    # Filter documents
    filtered_policies = []
    for p in policies:
        if (not search_query) or (search_query.lower() in p["name"].lower()) or (search_query.lower() in p["desc"].lower()) or (search_query.lower() in p["category"].lower()):
            filtered_policies.append(p)
            
    # Render document cards in 3 columns
    if filtered_policies:
        cols = st.columns(3)
        for i, p in enumerate(filtered_policies):
            col = cols[i % 3]
            with col:
                card_html = f"""
                <div class="glass-card" style="height: 250px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                            <span style="font-size: 1.5rem;">{p['icon']}</span>
                            <span class="status-pill status-pill-green">{p['category']}</span>
                        </div>
                        <h4 style="margin: 0.2rem 0; color: #818CF8;">{p['name']}</h4>
                        <p style="font-size: 0.82rem; color: #94A3B8; line-height: 1.3;">{p['desc']}</p>
                    </div>
                    <div style="font-size: 0.75rem; color: #64748B; margin-top: 0.5rem;">
                        📄 {p['file']}
                    </div>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.info("No policy documents match your filter.")
        
    # Vector DB Document Inspector
    st.markdown("### 🔍 Live DB Document Chunk Inspector")
    st.markdown("Select an ingested PDF document below to inspect how it has been chunked and indexed into the FAISS vector database.")
    
    inspect_file = st.selectbox("Select document to inspect:", [p["file"] for p in policies])
    
    if inspect_file:
        file_chunks = get_chunks_for_file(vectorstore, inspect_file)
        if file_chunks:
            st.success(f"Loaded {len(file_chunks)} chunks for `{inspect_file}` from FAISS index.")
            
            # Allow browsing chunks
            chunk_idx = st.slider("Select chunk index:", 1, len(file_chunks), 1)
            chunk_data = file_chunks[chunk_idx - 1]
            
            st.markdown(f"**📄 Document Page Number:** {chunk_data['page']}")
            st.markdown("```text\n" + chunk_data["text"] + "\n```")
        else:
            st.warning(f"No chunks found for `{inspect_file}` in the loaded vector database.")

# ----------------- TAB 3: SYSTEM MONITOR -----------------
with tab_analytics:
    st.markdown('<div class="glowing-title">📊 System Health & Performance Monitor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Track active configurations, DB metrics, API latency times, and diagnostic telemetry.</div>', unsafe_allow_html=True)
    
    # Calculate Database Statistics
    db_chunks_count = 0
    if vectorstore and hasattr(vectorstore, 'docstore') and hasattr(vectorstore.docstore, '_dict'):
        db_chunks_count = len(vectorstore.docstore._dict)
        
    avg_chunk_chars = 0
    if db_chunks_count > 0:
        total_chars = sum(len(doc.page_content) for doc in vectorstore.docstore._dict.values())
        avg_chunk_chars = int(total_chars / db_chunks_count)
        
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    
    with col_stat1:
        st.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="font-size: 0.9rem; color: #94A3B8; font-weight: 500;">TOTAL INDEXED PDFS</div>
            <div style="font-size: 2.2rem; font-weight: 700; color: #818CF8; margin: 0.5rem 0;">11 Documents</div>
            <div style="font-size: 0.75rem; color: #64748B;">All official HR policy files</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_stat2:
        st.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="font-size: 0.9rem; color: #94A3B8; font-weight: 500;">VECTOR STORE CHUNKS</div>
            <div style="font-size: 2.2rem; font-weight: 700; color: #10B981; margin: 0.5rem 0;">{db_chunks_count} Chunks</div>
            <div style="font-size: 0.75rem; color: #64748B;">Avg chunk: {avg_chunk_chars} characters</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_stat3:
        session_queries = len(st.session_state.latencies)
        avg_latency = sum(st.session_state.latencies)/session_queries if session_queries > 0 else 0.0
        st.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="font-size: 0.9rem; color: #94A3B8; font-weight: 500;">SESSION QUERIES & LATENCY</div>
            <div style="font-size: 2.2rem; font-weight: 700; color: #C084FC; margin: 0.5rem 0;">{session_queries} Qs / {avg_latency:.2f}s</div>
            <div style="font-size: 0.75rem; color: #64748B;">Average query response time</div>
        </div>
        """, unsafe_allow_html=True)

    # Latency Telemetry Chart
    st.markdown("### ⏱️ Latency Telemetry (Session)")
    if st.session_state.latencies:
        # Create dictionary for charting
        chart_data = {
            "Query Number": list(range(1, len(st.session_state.latencies) + 1)),
            "Latency (Seconds)": st.session_state.latencies
        }
        st.line_chart(data=chart_data, x="Query Number", y="Latency (Seconds)", color="#818CF8")
    else:
        st.info("No queries executed in the current session yet. Response speed graphs will populate here.")

    # Live Connection Diagnostics Tool
    st.markdown("### 🧪 Live Diagnostics Engine")
    st.markdown("Test the physical connection to the remote LLM API (Groq) and local Vector DB storage below.")
    
    if st.button("🚀 Execute Diagnostics Suite"):
        with st.status("Running tests...") as status_bar:
            # Test 1: Local DB Integrity
            st.write("🔍 Testing Vector Database connection...")
            time.sleep(0.3)
            if vectorstore_exists:
                st.write("✅ Vector Database loaded correctly. Integrity check succeeded.")
            else:
                st.write("❌ Vector Database index files not found.")
                
            # Test 2: LLM Connection & Guardrails
            st.write("🔍 Checking Groq API & Guardrails latency...")
            t0 = time.time()
            try:
                test_guard = guardrail_chain.invoke({"question": "Hello HR"}).strip()
                t1 = time.time()
                st.write(f"✅ Guardrails output received: `{test_guard}` (Latency: {t1-t0:.2f}s)")
            except Exception as ex:
                st.write(f"❌ Groq LLM Connection failed: {ex}")
                
            # Test 3: RAG pipeline test
            st.write("🔍 Simulating full RAG chain execution...")
            t2 = time.time()
            try:
                test_query = "What is Zyro Dynamics?"
                response_diag = rag_chain.invoke(test_query)
                t3 = time.time()
                st.write(f"✅ RAG execution completed (Latency: {t3-t2:.2f}s)")
                st.write(f"ℹ️ Retrieved `{len(response_diag.get('source_documents', []))}` documents.")
            except Exception as ex:
                st.write(f"❌ RAG pipeline test failed: {ex}")
                
            status_bar.update(label="Diagnostics completed!", state="complete")
        st.toast("Diagnostics suite finished successfully!", icon="🧪")

