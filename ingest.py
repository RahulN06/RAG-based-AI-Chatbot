from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone
from config import PINECONE_API_KEY, PINECONE_INDEX


# Load PDF
loader = PyPDFLoader("data/Ebook-Agentic-AI.pdf")

documents = loader.load()


# Split PDF text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)


# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5"
)


# Pinecone
pc = Pinecone(
    api_key=PINECONE_API_KEY
)

index = pc.Index(PINECONE_INDEX)


vectors = []


for i, chunk in enumerate(chunks):

    vector = embeddings.embed_query(
        chunk.page_content
    )

    vectors.append(
        {
            "id": str(i),
            "values": vector,
            "metadata": {
                "text": chunk.page_content
            }
        }
    )


index.upsert(
    vectors=vectors
)


print("Upload Completed")
print("Chunks:", len(chunks))