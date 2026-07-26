import streamlit as st

from graph import graph


st.set_page_config(
    page_title="Agentic AI RAG Chatbot",
    page_icon="🤖"
)


st.title("🤖 Agentic AI eBook RAG Chatbot")


question = st.text_input(
    "Ask something from Agentic AI eBook"
)


if question:

    with st.spinner("Searching document..."):

        result = graph.invoke(
            {
                "question": question
            }
        )


    st.subheader("Answer")

    st.write(
        result["answer"]
    )


    st.subheader("Confidence Score")

    st.write(
        result["confidence"]
    )


    st.subheader("Retrieved Context")


    for i, ctx in enumerate(result["context"]):

        with st.expander(
            f"Chunk {i+1}"
        ):
            st.write(ctx)