import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.1
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def process_files_to_db(uploaded_files):
    all_docs = []

    for uploaded_file in uploaded_files:
        content = uploaded_file.read().decode("utf-8")

        doc = Document(
            page_content=content,
            metadata={"source": uploaded_file.name}
        )

        all_docs.append(doc)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    split_docs = splitter.split_documents(all_docs)

    vector_db = FAISS.from_documents(
        split_docs,
        embeddings
    )

    vector_db.save_local("faiss_repo_index")

def format_docs(docs):
    text = ""

    for doc in docs:
        source = doc.metadata.get("source", "Unknown File")

        text += (
            f"File Name: {source}\n"
            f"{doc.page_content}\n\n"
        )

    return text

def get_repo_chain():
    vector_db = FAISS.load_local(
        "faiss_repo_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 4}
    )

    template = """
You are a repository analyzer AI.

Answer only from the given code context.

Context:
{context}

Question:
{question}

Rules:
1. Answer only using the uploaded code.
2. Mention file names if possible.
3. If answer is not found, reply exactly:
"Information not found in the provided source files."
4. Do not guess.

Answer:
"""

    prompt = ChatPromptTemplate.from_template(template)

    def ask_question(question):
        docs = retriever.invoke(question)

        context = format_docs(docs)

        formatted_prompt = prompt.format(
            context=context,
            question=question
        )

        response = llm.invoke(formatted_prompt)

        return response.content

    return ask_question