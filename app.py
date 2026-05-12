import streamlit as st
import os
import tempfile
import traceback
from dotenv import load_dotenv

# Try to load everything, catch any silent import errors
try:
    from src.rag_pipeline import process_document, create_vector_store
    from src.graph import AgentState, create_debate_graph

    load_dotenv()

    st.set_page_config(page_title="Dialectic-RAG", page_icon="⚖️", layout="wide")

    # Custom CSS for a more attractive UI
    st.markdown("""
        <style>
        .stApp {
            background-color: #f8f9fa;
        }
        .main-header {
            font-family: 'Inter', sans-serif;
            color: #1E3A8A;
            text-align: center;
            padding-bottom: 2rem;
            border-bottom: 2px solid #E5E7EB;
            margin-bottom: 2rem;
        }
        .agent-debate-container {
            background-color: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            margin-top: 20px;
        }
        .stButton>button {
            background-color: #3B82F6;
            color: white;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: bold;
            border: none;
            transition: all 0.2s ease;
        }
        .stButton>button:hover {
            background-color: #2563EB;
            box-shadow: 0 4px 6px rgba(59, 130, 246, 0.3);
            transform: translateY(-1px);
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<h1 class='main-header'>⚖️ Dialectic-RAG: Multi-Agent Debate System</h1>", unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙️ Configuration")
        groq_api_key = st.text_input("Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password")
        
        st.markdown("---")
        st.markdown("### About")
        st.info(
            "This application uses a multi-agent system to answer your queries.\n\n"
            "- 🧠 **Synthesizer**: Retrieves facts and proposes answers.\n"
            "- 🕵️ **Skeptic**: Critiques the proposed answers against the source text.\n"
            "- ⚖️ **Judge**: Delivers the final, balanced verdict."
        )

    if not groq_api_key or groq_api_key == "your_api_key_here":
        st.warning("⚠️ Please enter your Groq API Key in the sidebar or `.env` file to continue.")
        st.stop()

        
    # Layout using columns for better structure
    col_upload, col_query = st.columns([1, 1.5], gap="large")

    with col_upload:
        st.header("1️⃣ Upload Document")
        uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"], help="Upload the document you want the agents to analyze.")

        if uploaded_file and "vectorstore" not in st.session_state:
            with st.status("Building Vector Database...", expanded=True) as status:
                st.write(" Saving file...")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                    
                try:
                    st.write(" 📄 Extracting text and chunking...")
                    splits = process_document(tmp_path)
                    st.write(f" 🧩 Created {len(splits)} chunks. Generating embeddings...")
                    
                    vectorstore = create_vector_store(splits)
                    st.session_state.vectorstore = vectorstore
                    status.update(label="Vector Database built successfully!", state="complete", expanded=False)
                except Exception as e:
                    status.update(label=f"Error processing document: {e}", state="error")
                finally:
                    os.remove(tmp_path)

        if "vectorstore" in st.session_state:
            st.success("✅ Document loaded and ready for analysis.")
            
    with col_query:
        st.header("2️⃣ Ask a Question")
        user_query = st.text_area("What would you like to know about the document?", height=100, placeholder="E.g., What are the main conclusions of this report?")

        analyze_button = st.button("🚀 Start Analysis Debate")

    if analyze_button and user_query:
        if "vectorstore" not in st.session_state:
            st.warning("⚠️ Please upload a PDF document first.")
        else:
            st.divider()
            with st.spinner("🤖 Agents are reviewing the document and debating..."):
                try:
                    # 1. Retrieve logic
                    from src.rag_pipeline import get_retriever
                    retriever = get_retriever(st.session_state.vectorstore)
                    retrieved_docs = retriever.invoke(user_query)
                    
                    # 2. Run Graph
                    workflow = create_debate_graph()
                    
                    initial_state = {
                        "query": user_query,
                        "retrieved_docs": retrieved_docs,
                        "current_answer": "",
                        "skeptic_critique": "",
                        "revision_count": 0,
                        "max_revisions": 2, # Configure max loop count here
                        "debate_history": "",
                        "final_answer": ""
                    }
                    
                    st.markdown("### 🗣️ Agent Debate Log")
                    
                    # Create containers for real-time debate rendering
                    debate_container = st.container()
                    
                    # Stream the state updates
                    for event in workflow.stream(initial_state):
                        for node_name, state_update in event.items():
                            if node_name == "synthesizer":
                                with debate_container:
                                    with st.chat_message("assistant", avatar="🧠"):
                                        st.markdown("**Synthesizer Proposing Answer:**")
                                        st.write(state_update.get("current_answer", ""))
                            elif node_name == "skeptic":
                                with debate_container:
                                    with st.chat_message("user", avatar="🕵️"):
                                        st.markdown("**Skeptic Critique:**")
                                        st.write(state_update.get("skeptic_critique", ""))
                    
                    # After graph finishes, extract the final state
                    final_state = workflow.invoke(initial_state)
                    
                    st.success("🏁 Debate Concluded!")
                    
                    st.markdown("<div class='agent-debate-container'>", unsafe_allow_html=True)
                    st.subheader("⚖️ Final Judgement:")
                    st.markdown(final_state["final_answer"])
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Error during agent debate: {e}")
                    st.exception(e)

except Exception as e:
    st.error("A critical error occurred while loading the application:")
    st.exception(e)
    st.code(traceback.format_exc())
