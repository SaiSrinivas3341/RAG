import fitz
import os
import re
import shutil
import pytesseract
from PIL import Image
import streamlit as st

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

from sentence_transformers import CrossEncoder

# 🔴 CONFIG
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

DOCS_FOLDER = "docs"
IMAGE_DIR = "page_images"
CHROMA_DIR = "chroma_db_bge"

DEBUG_REBUILD = False
DEBUG_PAGE_VIEW = True

os.makedirs(IMAGE_DIR, exist_ok=True)

st.title("🚀 Multi-PDF RAG Assistant (History + ReRank 🔥)")

# 🧠 MEMORY INIT
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 🔥 EMBEDDINGS (768 dim)
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)

# 🔥 RERANKER
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 🔥 TEXT EXTRACTION
def extract_text_from_page(page, image_path):
    text = page.get_text("text")

    if len(text.strip()) < 50:
        try:
            img = Image.open(image_path)
            text = pytesseract.image_to_string(img, config="--oem 3 --psm 6")
        except:
            text = ""

    return text

# 🔥 CLEANING
def clean_ocr_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'www\.\S+', ' ', text)
    text = re.sub(r'\b\d{6,}\b', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s.,]', ' ', text)
    text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()

    sentences = re.split(r'[.]', text)
    clean_sentences = []

    for s in sentences:
        words = s.split()
        short_ratio = len([w for w in words if len(w) <= 2]) / (len(words) + 1)

        if len(words) > 8 and len(s) > 60 and short_ratio < 0.4:
            clean_sentences.append(s.strip())

    return ". ".join(clean_sentences)

# 🔥 BUILD DOCUMENTS
def build_documents():
    documents = []

    pdf_files = [f for f in os.listdir(DOCS_FOLDER) if f.endswith(".pdf")]

    for pdf_file in pdf_files:
        pdf_path = os.path.join(DOCS_FOLDER, pdf_file)

        st.subheader(f"📘 Processing: {pdf_file}")
        pdf = fitz.open(pdf_path)

        for page_num in range(len(pdf)):
            page = pdf[page_num]

            pix = page.get_pixmap()
            image_path = f"{IMAGE_DIR}/{pdf_file}_page_{page_num}.png"
            pix.save(image_path)

            raw_text = extract_text_from_page(page, image_path)
            cleaned_text = clean_ocr_text(raw_text)

            if DEBUG_PAGE_VIEW:
                st.subheader(f"📄 {pdf_file} | Page {page_num}")
                with st.expander("🔍 View Full Cleaned Page"):
                    st.write(cleaned_text)

            if len(cleaned_text.split()) < 30:
                continue

            documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata={
                        "image": image_path,
                        "page": page_num,
                        "source": pdf_file
                    }
                )
            )

    return documents

# 🔥 LOAD / BUILD DB
@st.cache_resource
def load_data():

    def create_db():
        documents = build_documents()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=350,
            chunk_overlap=70
        )

        docs = splitter.split_documents(documents)
        docs = [d for d in docs if len(d.page_content.split()) > 50]

        vectorstore = Chroma.from_documents(
            docs,
            embedding=embeddings,
            persist_directory=CHROMA_DIR
        )

        vectorstore.persist()
        return vectorstore

    if os.path.exists(CHROMA_DIR) and not DEBUG_REBUILD:
        return Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )

    return create_db()

# 🔥 LOAD DB
vectorstore = load_data()
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = Ollama(model="llama3")

# 🔥 QUERY FUNCTION (NOW HISTORY-AWARE)
def ask(query):
    global vectorstore, retriever

    try:
        results = retriever.invoke(query)

    except Exception as e:
        if "dimension" in str(e).lower():
            st.warning("⚠️ Embedding mismatch detected. Rebuilding DB...")

            shutil.rmtree(CHROMA_DIR)

            vectorstore = load_data()
            retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

            results = retriever.invoke(query)
        else:
            raise e

    # 🔥 RERANK
    pairs = [(query, doc.page_content) for doc in results]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
    top_docs = [doc for _, doc in ranked[:3]]

    st.subheader("🎯 Top Results")
    for doc in top_docs:
        st.write(f"📄 {doc.metadata['source']} | Page {doc.metadata['page']}")
        st.write(doc.page_content[:300])
        st.write("------")

    context = "\n\n".join([doc.page_content for doc in top_docs])

    images = list(set([
        doc.metadata.get("image") for doc in top_docs if "image" in doc.metadata
    ]))

    # 🧠 BUILD CHAT HISTORY
    history_text = ""
    for q, a in st.session_state.chat_history:
        history_text += f"User: {q}\nAssistant: {a}\n"

    # 🔥 HISTORY-AWARE PROMPT
    prompt = f"""
You are a helpful assistant.

Use BOTH:
1. Previous conversation (chat history)
2. Retrieved context

Rules:
- Prefer context if available
- Use history for follow-up questions
- Do NOT hallucinate

Chat History:
{history_text}

Context:
{context}

Current Question:
{query}
"""

    answer = llm.invoke(prompt)

    # 💾 SAVE MEMORY
    st.session_state.chat_history.append((query, answer))

    return answer, images

# 🔹 UI (CHAT STYLE)
query = st.chat_input("Ask something about documents...")

# 🧾 SHOW CHAT HISTORY
for q, a in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)

if query:
    with st.chat_message("user"):
        st.write(query)

    answer, images = ask(query)

    with st.chat_message("assistant"):
        st.write(answer)

    if images:
        st.subheader("🖼️ Related Pages")
        for img in images:
            if os.path.exists(img):
                st.image(img)