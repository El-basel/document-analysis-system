import streamlit as st
from streamlit_extras.add_vertical_space import add_vertical_space
from streamlit_lottie import st_lottie
import json
import io
import os

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(page_title="DocMind – AI Study Assistant", page_icon="✨", layout="wide")

# -----------------------------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------------------------
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# -----------------------------------------------------
# LOAD LOTTIE ANIMATIONS
# -----------------------------------------------------
def load_lottie(path):
    # Ensure the file exists or handle error gracefully
    try:
        with open(path, "r") as f:
            return json.load(f)
    except:
        return None

lottie_upload = load_lottie("animate_upload.json")
lottie_brain = load_lottie("ai_brain.json")
lottie_reading = load_lottie("reading.json")

# -----------------------------------------------------
# HEADER UI
# -----------------------------------------------------
st.markdown(
    """
    <style>
        .title {
            font-size: 55px;
            font-weight: 900;
            background: linear-gradient(90deg, #4f46e5, #9333ea);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            font-size: 22px;
            color: #444;
            margin-top: -10px;
        }
        .glass {
            background: rgba(255, 255, 255, 0.09);
            padding: 30px;
            border-radius: 30px;
            backdrop-filter: blur(12px);
            border: 1.5px solid rgba(255,255,255,0.2);
            box-shadow: 0 0 25px rgba(0,0,0,0.12);
        }
    </style>
    """, unsafe_allow_html=True
)

st.markdown("<div class='title'>DocMind — AI Study Partner ✨</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload your document and let AI summarize, analyze, generate questions, and chat with it.</div>", unsafe_allow_html=True)

add_vertical_space(2)

col1, col2 = st.columns([1.2, 1])
with col1:
    if lottie_brain:
        st_lottie(lottie_brain, height=300)
with col2:
    st.markdown(
        """
        <div class='glass'>
            <h3>🔍 What DocMind Can Do:</h3>
            <ul>
                <li>📘 Generate Smart Summaries</li>
                <li>📝 Create MCQs + Essay Questions</li>
                <li>💬 Chat with Your Document (RAG)</li>
                <li>⚡ Ultra-Fast Processing</li>
            </ul>
        </div>
        """, unsafe_allow_html=True
    )

# -----------------------------------------------------
# LOAD MODEL + EMBEDDINGS
# -----------------------------------------------------
@st.cache_resource
def load_model():
    return OllamaLLM(model="llama3")

@st.cache_resource
def load_embeddings():
    return OllamaEmbeddings(model="llama3")

model = load_model()
embeddings = load_embeddings()

# -----------------------------------------------------
# CORE PROCESSING FUNCTIONS
# -----------------------------------------------------
def process_document(pdf_path):
    """
    Loads, splits, creates vector store, and generates summary/questions.
    Returns a dictionary of results to store in session_state.
    """
    # 1. Load and Split
    loader = PyPDFLoader(pdf_path)
    docs = loader.load_and_split()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    
    # 2. Create Vector Store
    vectorstore = DocArrayInMemorySearch.from_documents(chunks, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    # 3. Generate Summary & Questions
    # (We pass the retriever to the chains)
    
    template_questions = """
    Based on the document context, generate:
    - 5 MCQs (each with 4 choices, indicate correct answer)
    - 5 Essay Questions

    Context:
    {context}
    """

    template_summary = """
    Summarize the following content in simple, clear English:

    {context}
    """

    prompt_q = PromptTemplate.from_template(template_questions)
    prompt_s = PromptTemplate.from_template(template_summary)

    chain_q = ({"context": retriever} | prompt_q | model | StrOutputParser())
    chain_s = ({"context": retriever} | prompt_s | model | StrOutputParser())

    # Invoke chains
    summary = chain_s.invoke("summarize")
    questions = chain_q.invoke("generate questions")
    
    return {
        "summary": summary,
        "questions": questions,
        "vectorstore": vectorstore, # Store the actual object
        "file_name": pdf_path
    }

# -----------------------------------------------------
# EXPORT PDF
# -----------------------------------------------------
def generate_pdf(summary, questions):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Helper to handle text wrapping simply
    text_object = c.beginText(2 * cm, height - 3 * cm)
    text_object.setFont("Helvetica-Bold", 16)
    text_object.textLine("DocMind – AI Study Report")
    text_object.moveCursor(0, 20)
    
    text_object.setFont("Helvetica-Bold", 14)
    text_object.textLine("📘 Summary")
    text_object.setFont("Helvetica", 11)
    text_object.moveCursor(0, 10)
    
    # Simple line splitting for PDF (Note: Real apps need robust wrapping)
    for line in summary.split('\n'):
        text_object.textLine(line[:90]) # Rudimentary wrapping
        if len(line) > 90:
             text_object.textLine(line[90:180])

    text_object.moveCursor(0, 20)
    text_object.setFont("Helvetica-Bold", 14)
    text_object.textLine("📝 Generated Questions")
    text_object.setFont("Helvetica", 11)
    text_object.moveCursor(0, 10)
    
    for line in questions.split('\n'):
        text_object.textLine(line[:90])
        if len(line) > 90:
             text_object.textLine(line[90:180])

    c.drawText(text_object)
    c.save()
    buffer.seek(0)
    return buffer

# -----------------------------------------------------
# MAIN UI LOGIC
# -----------------------------------------------------
st.markdown("### 📄 Upload PDF File")
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    # Save file temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Check if we need to process (New file uploaded or not yet processed)
    # We use a flag inside session state to prevent re-running on every click
    if st.session_state.processed_data is None:
        
        if lottie_upload:
            st_lottie(lottie_upload, height=180)
        
        with st.spinner("Processing document (Indexing & Summarizing)..."):
            # This is the heavy lifting - done ONLY once
            results = process_document("temp.pdf")
            
            # Store results in Session State
            st.session_state.processed_data = results
            st.session_state.vector_store = results["vectorstore"]
            
        st.success("PDF Processed Successfully!")
        st.rerun() # Refresh to show content

    # -----------------------------------------------------
    # DISPLAY RESULTS (From Session State)
    # -----------------------------------------------------
    if st.session_state.processed_data:
        data = st.session_state.processed_data
        
        st.markdown("## 📘 Summary")
        if lottie_reading:
            st_lottie(lottie_reading, height=150)
        st.write(data["summary"])

        st.markdown("## 📝 Generated Questions")
        st.write(data["questions"])

        pdf_buffer = generate_pdf(data["summary"], data["questions"])
        st.download_button("📥 Download PDF", data=pdf_buffer, file_name="DocMind_Report.pdf", mime="application/pdf")

        # -----------------------------------------------------
        # CHATBOT SECTION
        # -----------------------------------------------------
        st.markdown("---")
        st.markdown("## 💬 Chat with Your Document")

        # Get retriever from stored vectorstore
        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})

        # Helper to format docs
        def docs_to_text(docs):
            return "\n\n".join([d.page_content for d in docs])

        chat_template = """
        You are an expert AI tutor.
        Answer ONLY using the document.
        If the answer is not there, say: "I don't know."

        Chat History:
        {history}

        Relevant Context:
        {context}

        User Question:
        {question}

        Answer:
        """

        chat_prompt = PromptTemplate(
            template=chat_template,
            input_variables=["history", "context", "question"]
        )

        # We define the chain dynamically inside the chat loop or just once
        # Using RunnablePassthrough is cleaner
        rag_chain = (
            {
                "context": lambda x: docs_to_text(retriever.invoke(x["question"])),
                "history": lambda x: x["history"],
                "question": lambda x: x["question"]
            }
            | chat_prompt
            | model
            | StrOutputParser()
        )

        # Display Chat History
        for msg in st.session_state.chat_history:
            role = "user" if msg["role"] == "user" else "assistant"
            with st.chat_message(role):
                st.markdown(msg["content"])

        # Chat Input Area (Replaces text_input + button for better performance)
        if prompt := st.chat_input("Ask something about the document..."):
            
            # 1. Add user message to history
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # 2. Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Format history string for the LLM
                    history_text = "\n".join(
                        [f"{m['role'].capitalize()}: {m['content']}" for m in st.session_state.chat_history]
                    )
                    
                    response = rag_chain.invoke({
                        "question": prompt, 
                        "history": history_text
                    })
                    
                    st.markdown(response)
            
            # 3. Add AI response to history
            st.session_state.chat_history.append({"role": "assistant", "content": response})

else:
    # Reset state if file is removed
    if st.session_state.processed_data is not None:
        st.session_state.processed_data = None
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        
    st.info("💡 Upload a PDF to begin.")