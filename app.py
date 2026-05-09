import streamlit as st
from langchainhelper import process_files_to_db, get_repo_chain

st.title("RepoRover")

uploaded_files = st.file_uploader(
    "Upload source files",
    accept_multiple_files=True
)

if uploaded_files:
    process_files_to_db(uploaded_files)

    user_query = st.text_input(
        "Ask a question about the code"
    )

    if user_query:
        chain = get_repo_chain()
        response = chain(user_query)
        st.write(response)