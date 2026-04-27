"""
AI Student Study Portal - RAG Application
Developed by: N. Mokshasai @ Edu-Versity, Bangalore
A production-grade Retrieval-Augmented Generation application for intelligent document Q&A
"""

import streamlit as st
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import tempfile
import time

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Study Portal | Edu-Versity",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM CSS STYLING - DEEP TEAL & SLATE DARK THEME
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* Global Theme Variables */
    :root {
        --primary-teal: #008B8B;
        --dark-teal: #006666;
        --slate-bg: #1E293B;
        --slate-dark: #0F172A;
        --slate-light: #334155;
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
        --accent-cyan: #22D3EE;
    }
    
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, var(--slate-dark) 0%, var(--slate-bg) 100%);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--dark-teal) 0%, var(--slate-bg) 100%);
        border-right: 2px solid var(--primary-teal);
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: var(--accent-cyan) !important;
        font-weight: 700;
    }
    
    /* Header Styling */
    .main-header {
        background: linear-gradient(90deg, var(--primary-teal), var(--dark-teal));
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 139, 139, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: var(--accent-cyan);
        font-size: 1.1rem;
        font-weight: 500;
    }
    
    /* Chat Message Styling */
    .user-message {
        background: linear-gradient(135deg, var(--slate-light), var(--slate-bg));
        padding: 1.2rem;
        border-radius: 18px;
        margin: 1rem 0;
        border-left: 4px solid var(--accent-cyan);
        box-shadow: 0 4px 12px rgba(34, 211, 238, 0.2);
    }
    
    .assistant-message {
        background: linear-gradient(135deg, var(--dark-teal), var(--primary-teal));
        padding: 1.2rem;
        border-radius: 18px;
        margin: 1rem 0;
        border-left: 4px solid var(--accent-cyan);
        box-shadow: 0 4px 12px rgba(0, 139, 139, 0.3);
    }
    
    .message-content {
        color: var(--text-primary);
        font-size: 1.05rem;
        line-height: 1.7;
    }
    
    .avatar {
        font-size: 1.8rem;
        margin-right: 0.8rem;
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(90deg, var(--primary-teal), var(--dark-teal));
        color: white;
        border: none;
        padding: 0.7rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(0, 139, 139, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(34, 211, 238, 0.4);
        background: linear-gradient(90deg, var(--dark-teal), var(--primary-teal));
    }
    
    /* Input Fields */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background-color: var(--slate-light);
        color: var(--text-primary);
        border: 2px solid var(--primary-teal);
        border-radius: 10px;
        padding: 0.8rem;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: var(--accent-cyan);
        box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.2);
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background-color: var(--slate-light);
        border: 2px dashed var(--primary-teal);
        border-radius: 12px;
        padding: 1.5rem;
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background-color: var(--slate-light);
        border-radius: 8px;
        color: var(--accent-cyan);
        font-weight: 600;
    }
    
    /* Credits Section */
    .credits-box {
        background: linear-gradient(135deg, var(--slate-bg), var(--slate-dark));
        padding: 1.5rem;
        border-radius: 12px;
        border: 2px solid var(--primary-teal);
        margin-top: 2rem;
        text-align: center;
    }
    
    .credits-box h4 {
        color: var(--accent-cyan);
        margin-bottom: 0.5rem;
    }
    
    .credits-box p {
        color: var(--text-secondary);
        font-size: 0.95rem;
    }
    
    /* Success/Info Messages */
    .stSuccess, .stInfo {
        background-color: var(--slate-light);
        color: var(--text-primary);
        border-left: 4px solid var(--primary-teal);
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: var(--accent-cyan) !important;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════════

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "processed_pdf" not in st.session_state:
    st.session_state.processed_pdf = False

# ═══════════════════════════════════════════════════════════════════════════
# CORE RAG FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def process_pdf(pdf_file):
    """
    Process uploaded PDF and create FAISS vector store
    
    Pipeline:
    1. Save uploaded file to temporary location
    2. Load PDF using PyPDFLoader
    3. Split text into chunks (1000 chars, 200 overlap)
    4. Generate embeddings using HuggingFace (local, no API key needed)
    5. Create FAISS index for semantic search
    """
    try:
        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(pdf_file.getvalue())
            tmp_path = tmp_file.name
        
        # Load PDF
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        
        # Create embeddings using HuggingFace (no API key needed)
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Create FAISS vector store
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        return vector_store, len(chunks)
    
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return None, 0


def create_gemini_chain(vector_store, api_key):
    """
    Create RAG chain using Gemini 1.5 Flash
    """
    prompt_template = """You are an AI Study Assistant for Edu-Versity. Your task is to help students understand their study materials.

STRICT INSTRUCTIONS:
- Answer ONLY based on the context provided below
- If the answer is not in the context, say "I cannot find this information in the uploaded document."
- Do not use external knowledge or make assumptions
- Be concise, clear, and educational in your responses
- Cite specific information from the context when relevant

Context from the PDF:
{context}

Student Question: {question}

Your Answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template, 
        input_variables=["context", "question"]
    )
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.3
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain


def create_qa_chain(vector_store, api_key=None):
    """
    Create RAG chain using Ollama with qwen2.5:0.5b model
    
    Components:
    - LLM: Ollama qwen2.5:0.5b (local)
    - Retriever: FAISS with top 5 similar chunks
    - Prompt: Strict instruction to answer only from provided context
    """
    
    # Custom prompt template for strict grounding
    prompt_template = """You are an AI Study Assistant for Edu-Versity. Your task is to help students understand their study materials.

STRICT INSTRUCTIONS:
- Answer ONLY based on the context provided below
- If the answer is not in the context, say "I cannot find this information in the uploaded document."
- Do not use external knowledge or make assumptions
- Be concise, clear, and educational in your responses
- Cite specific information from the context when relevant

Context from the PDF:
{context}

Student Question: {question}

Your Answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template, 
        input_variables=["context", "question"]
    )
    
    # Initialize Ollama LLM (local, no API key needed)
    llm = Ollama(
        model="qwen2.5:0.5b",
        base_url="http://localhost:11434",
        temperature=0.3
    )
    
    # Create retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain


def generate_study_guide(vector_store, api_key=None):
    """
    Generate a comprehensive study guide summary of the entire document
    Using local Ollama model
    """
    try:
        # Retrieve broader context for summary
        retriever = vector_store.as_retriever(search_kwargs={"k": 10})
        docs = retriever.get_relevant_documents("Provide a comprehensive overview and summary")
        
        # Combine content
        combined_text = "\n\n".join([doc.page_content for doc in docs])
        
        # Summary prompt
        summary_prompt = f"""Based on the following excerpts from a study document, create a comprehensive Study Guide Summary.

Include:
1. Main Topics & Key Concepts
2. Important Definitions
3. Critical Points to Remember
4. Suggested Focus Areas

Document Excerpts:
{combined_text[:4000]}  # Limit to avoid token overflow

Provide a well-structured study guide:"""

        llm = Ollama(
            model="qwen2.5:0.5b",
            base_url="http://localhost:11434",
            temperature=0.5
        )
        
        summary = llm.invoke(summary_prompt)
        return summary
    
    except Exception as e:
        return f"Error generating study guide: {str(e)}"


def typewriter_effect(text, placeholder):
    """
    Simulate typewriter effect for AI responses
    """
    displayed_text = ""
    for char in text:
        displayed_text += char
        placeholder.markdown(f'<div class="message-content">{displayed_text}▌</div>', unsafe_allow_html=True)
        time.sleep(0.01)
    
    # Final display without cursor
    placeholder.markdown(f'<div class="message-content">{displayed_text}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🔑 API Configuration")
    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        help="Enter your Google Gemini API key from https://makersuite.google.com/app/apikey"
    )
    
    st.markdown("---")
    
    st.markdown("### 📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload PDF Study Material",
        type=['pdf'],
        help="Upload a PDF document to start asking questions"
    )
    
    # Process PDF button
    if uploaded_file:
        if st.button("🚀 Process Document", use_container_width=True):
            with st.spinner("🔄 Processing PDF and building knowledge base..."):
                vector_store, num_chunks = process_pdf(uploaded_file)
                
                if vector_store:
                    st.session_state.vector_store = vector_store
                    st.session_state.qa_chain = create_qa_chain(vector_store)
                    st.session_state.processed_pdf = True
                    st.success(f"✅ Processed {num_chunks} text chunks successfully!")
                else:
                    st.error("❌ Failed to process PDF")
    
    # Auto-summary button
    if st.session_state.processed_pdf:
        st.markdown("---")
        st.markdown("### 📋 Document Summary")
        if st.button("📚 Generate Study Guide", use_container_width=True):
            with st.spinner("✍️ Creating comprehensive study guide..."):
                summary = generate_study_guide(st.session_state.vector_store)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"**📖 STUDY GUIDE SUMMARY**\n\n{summary}",
                    "sources": []
                })
                st.rerun()
    
    # Credits section
    st.markdown("---")
    st.markdown("""
    <div class="credits-box">
        <h4>🎓 Internship Credits</h4>
        <p><strong>Developed by:</strong><br>K.Gayathri</p>
        <p><strong>Organization:</strong><br>Edu-Versity, Bangalore</p>
        <p><strong>Project:</strong><br>AI Student Study Portal</p>
        <p style="font-size: 0.85rem; margin-top: 1rem; color: var(--text-secondary);">
            Production-Grade RAG Application<br>
            © 2024 Edu-Versity
        </p>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION INTERFACE
# ═══════════════════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div class="main-header">
    <h1>📚 AI Student Study Portal</h1>
    <p>Intelligent Document Q&A | Powered by RAG & Gemini 1.5 Flash</p>
</div>
""", unsafe_allow_html=True)

# Check if system is ready
if not uploaded_file:
    st.info("👈 Please upload a PDF document in the sidebar to begin studying")
elif not st.session_state.processed_pdf:
    st.info("👈 Click 'Process Document' to analyze your PDF and start asking questions")
else:
    # Display chat history
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="user-message">
                <span class="avatar">👨‍🎓</span>
                <div class="message-content">{message["content"]}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="assistant-message">
                <span class="avatar">🤖</span>
                <div class="message-content">{message["content"]}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Display sources if available
            if message.get("sources"):
                with st.expander("📑 View Source Citations"):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(f"""
                        **Source {idx}** (Page {source.metadata.get('page', 'N/A')})
                        ```
                        {source.page_content[:300]}...
                        ```
                        """)
    
    # Chat input
    st.markdown("---")
    user_question = st.text_input(
        "💬 Ask a question about your study material:",
        placeholder="e.g., What are the main topics covered in this document?",
        key="user_input"
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    
    with col1:
        ask_button = st.button("🔍 Ask", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear Chat", use_container_width=True)
    
    if clear_button:
        st.session_state.chat_history = []
        st.rerun()
    
    # Process question
    if ask_button and user_question:
        # Add user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })
        
        # Generate response
        with st.spinner("🤔 Thinking..."):
            success = False
            
            # Try Gemini First
            if api_key:
                try:
                    gemini_chain = create_gemini_chain(st.session_state.vector_store, api_key)
                    response = gemini_chain({"query": user_question})
                    answer = response['result']
                    source_docs = response.get('source_documents', [])
                    success = True
                except Exception as e:
                    e_str = str(e).lower()
                    if "429" in e_str or "quota" in e_str or "exhausted" in e_str:
                        st.warning("heavy trafic")
                    else:
                        st.warning(f"Gemini API Error: {str(e)}. Falling back...")
            
            # Fallback to Ollama if Gemini didn't succeed
            if not success:
                try:
                    response = st.session_state.qa_chain({"query": user_question})
                    answer = response['result']
                    source_docs = response.get('source_documents', [])
                    success = True
                except Exception as e:
                    error_msg = str(e)
                    if "connection" in error_msg.lower() or "refused" in error_msg.lower():
                        st.error("try after 45 gemini free tier facing isuues or u used all")
                    else:
                        st.error(f"Error generating response: {error_msg}")
                        
            if success:
                # Add assistant message
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_docs[:3]  # Top 3 sources
                })
                
                st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: var(--text-secondary); font-size: 0.9rem;">
    <p>Built with ❤️ using Streamlit, LangChain & Google Gemini | Edu-Versity AI Research Lab</p>
</div>
""", unsafe_allow_html=True)