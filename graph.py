from langgraph.graph import StateGraph
from chat import ask_question


def chatbot_node(state):
    question = state["question"]

    result = ask_question(question)

    return {
        "answer": result["answer"],
        "context": result["context"],
        "confidence": result["confidence"]
    }


workflow = StateGraph(dict)


workflow.add_node(
    "chatbot",
    chatbot_node
)


workflow.set_entry_point(
    "chatbot"
)


workflow.set_finish_point(
    "chatbot"
)


graph = workflow.compile()