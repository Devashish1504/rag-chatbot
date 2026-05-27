import os

from dotenv import load_dotenv

from pinecone import Pinecone, ServerlessSpec

from sentence_transformers import SentenceTransformer

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

# Embedding Model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Check existing indexes
existing_indexes = [
    index["name"]
    for index in pc.list_indexes()
]

# Create index if not exists
if INDEX_NAME not in existing_indexes:

    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

# Connect to index
index = pc.Index(INDEX_NAME)

# Store PDF chunks
def store_chunks(chunks):

    vectors = []

    for i, chunk in enumerate(chunks):

        embedding = embedding_model.encode(
            chunk.page_content
        ).tolist()

        vectors.append({
            "id": str(i),
            "values": embedding,
            "metadata": {
                "text": chunk.page_content
            }
        })

    index.upsert(vectors=vectors)

# Retrieve relevant chunks
def retrieve_query(query, top_k=3):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    return results