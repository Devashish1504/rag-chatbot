from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic

from utils.pinecone_store import retrieve_query

load_dotenv()

llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    temperature=0
)

def ask_question(query):

    results = retrieve_query(query)

    context = "\n".join([
        match["metadata"]["text"]
        for match in results["matches"]
    ])

    prompt = f"""
    Answer the question based on the context below.

    Context:
    {context}

    Question:
    {query}
    """

    response = llm.invoke(prompt)

    return response.content