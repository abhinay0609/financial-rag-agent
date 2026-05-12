from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv

import os

# ---------------------------------------------------
# LOAD ENV VARIABLES
# ---------------------------------------------------

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ---------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------

app = FastAPI(
    title="Financial Agentic RAG API",
    version="1.0"
)

# ---------------------------------------------------
# LOAD EMBEDDING MODEL
# ---------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------------------------------------------
# LOAD FAISS VECTORSTORE
# ---------------------------------------------------

vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# ---------------------------------------------------
# LOAD GEMINI MODEL
# ---------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

# ---------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# ---------------------------------------------------

class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    retrieved_context: str
    response: str


# ---------------------------------------------------
# ROOT ENDPOINT
# ---------------------------------------------------

@app.get("/")

def home():

    return {
        "message": "Financial Agentic RAG API is running successfully!"
    }


# ---------------------------------------------------
# QUERY ENDPOINT
# ---------------------------------------------------

@app.post("/query", response_model=QueryResponse)

def query_rag(request: QueryRequest):

    try:

        # -------------------------------------------
        # RETRIEVE DOCUMENTS
        # -------------------------------------------

        docs = retriever.invoke(request.query)

        # -------------------------------------------
        # BUILD CONTEXT
        # -------------------------------------------

        context = "\n\n".join(
            [doc.page_content[:800] for doc in docs]
        )

        # -------------------------------------------
        # PROMPT
        # -------------------------------------------

        prompt = f"""
        You are a Financial AI Assistant.

        Use the provided financial context to answer the user query.

        Context:
        {context}

        User Question:
        {request.query}

        Generate:
        1. Summary
        2. Key Insights
        3. Risks
        4. Future Outlook

        Provide structured financial analysis.
        """

        # -------------------------------------------
        # GENERATE RESPONSE
        # -------------------------------------------

        response = llm.invoke(prompt)

        final_response = str(response.content)

        # -------------------------------------------
        # RETURN RESPONSE
        # -------------------------------------------

        return QueryResponse(
            query=request.query,
            retrieved_context=context[:1500],
            response=final_response
        )

    except Exception as e:

        return QueryResponse(
            query=request.query,
            retrieved_context="",
            response=f"Error occurred: {str(e)}"
        )