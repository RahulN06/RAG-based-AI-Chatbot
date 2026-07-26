from pinecone import Pinecone

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from config import (
    PINECONE_API_KEY,
    PINECONE_INDEX,
    GROQ_API_KEY
)


# Same embedding model used during ingestion

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5"
)


# Pinecone connection

pc = Pinecone(
    api_key=PINECONE_API_KEY
)

index = pc.Index(
    PINECONE_INDEX
)


# Groq LLM

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant",
    temperature=0
)



def retrieve_context(question):

    # Convert question into vector
    query_vector = embeddings.embed_query(
        question
    )


    # Search Pinecone
    result = index.query(
        vector=query_vector,
        top_k=5,
        include_metadata=True
    )


    contexts = []
    scores = []


    for match in result["matches"]:

        if "text" in match["metadata"]:
            contexts.append(
                match["metadata"]["text"]
            )

        scores.append(
            match["score"]
        )


    # Calculate confidence score

    confidence = 0

    if scores:
        confidence = round(
            sum(scores) / len(scores),
            2
        )


    return contexts, confidence



def ask_question(question):

    contexts, confidence = retrieve_context(
        question
    )


    if not contexts:
        return {
            "answer": "I could not find this information in the document.",
            "context": [],
            "confidence": 0
        }


    context_text = "\n\n".join(
        contexts
    )


    prompt = f"""
You are an AI assistant.

Answer strictly from the provided context.
Do not use outside knowledge.

If the answer is not present in the context,
say:
"I could not find this information in the document."


Context:

{context_text}


Question:

{question}


Answer:
"""


    response = llm.invoke(
        prompt
    )


    return {

        "answer": response.content,

        "context": contexts,

        "confidence": confidence

    }



# Testing locally

if __name__ == "__main__":

    question = input("Ask your question: ")

    result = ask_question(question)


    print("\nAnswer:")
    print(result["answer"])


    print("\nConfidence:")
    print(result["confidence"])


    print("\nRetrieved Context:")
    for ctx in result["context"]:
        print("----------------")
        print(ctx)