from graph import graph


print("🤖 RAG Chatbot Started")


while True:

    question = input("\nYou: ")


    if question.lower()=="exit":
        break


    result = graph.invoke(
        {
            "question": question
        }
    )


    print("\nAI:")
    print(
        result["answer"]["answer"]
    )


    print("\nConfidence:")
    print(
        result["answer"]["confidence"]
    )


    print("\nRetrieved Context:")
    for c in result["answer"]["context"]:
        print("----------------")
        print(c[:300])