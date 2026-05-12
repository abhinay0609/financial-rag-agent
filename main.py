import streamlit as st
import requests

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Financial RAG Assistant",
    page_icon="💰",
    layout="wide"
)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("💰 Financial Agentic RAG Assistant")

st.markdown("""
Ask questions about:
- Adobe
- Amazon
- JPMorgan
- Mastercard
- Accenture

using AI-powered RAG pipeline.
""")

# -----------------------------------
# SESSION MEMORY
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# -----------------------------------
# USER INPUT
# -----------------------------------

user_query = st.chat_input(
    "Ask a financial question..."
)

# -----------------------------------
# HANDLE USER QUERY
# -----------------------------------

if user_query:

    # USER MESSAGE
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    # -----------------------------------
    # API CALL TO FASTAPI
    # -----------------------------------

    try:

        response = requests.post(

            "http://127.0.0.1:8000/query",

            json={
                "query": user_query
            }
        )

        result = response.json()

        answer = result["response"]

    except Exception as e:

        answer = f"Error: {str(e)}"

    # -----------------------------------
    # ASSISTANT RESPONSE
    # -----------------------------------

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    with st.chat_message("assistant"):

        st.markdown(answer)