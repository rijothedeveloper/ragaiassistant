import streamlit as st

from rag import add_pdf_to_chroma, answer_question


st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)


st.title("📄 PDF RAG Chatbot")
st.write("Upload PDF documents and ask questions based on their content.")


with st.sidebar:
    st.header("Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process PDFs"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            total_chunks = 0

            with st.spinner("Processing PDFs..."):
                for uploaded_file in uploaded_files:
                    chunks_added = add_pdf_to_chroma(
                        pdf_file=uploaded_file,
                        source_name=uploaded_file.name
                    )
                    total_chunks += chunks_added

            st.success(f"Processed PDFs. Added {total_chunks} chunks to ChromaDB.")


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_query = st.chat_input("Ask a question about your PDFs...")


if user_query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            result = answer_question(user_query)

            answer = result["answer"]
            sources = result["sources"]

            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.write(
                            f"File: {source['source']} | "
                            f"Page: {source['page']} | "
                            f"Distance: {source['distance']:.4f}"
                        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )