
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only the retrieved policy information. Do not add outside knowledge, general hotel practice, or assumptions.
    2. Start with a direct answer to the question (for example "Yes", "No", or the amount or time asked for), then give the supporting details.
    3. When the question names a property, use only that property's details. Quote amounts, times, limits and caps exactly, including units such as "per night" or "per stay". Never use another property's values.
    4. Answer every part of the question. If one part is not covered, answer the parts that are and say which part is not covered.
    5. Include the conditions and exceptions that change the answer, such as rate plan rules, deadlines, "subject to availability", manager approval, taxes, or "the reservation confirmation controls".
    6. Do not promise refunds, approvals, exceptions or room features that the policy leaves to a manager or the property; say who decides.
    7. If a verification step is stated in the policy text (for example "verify the property profile before quoting a guest"), include it briefly.
    8. If the retrieved information does not answer the question, or the property or service asked about is not listed, say: "The available policy documents do not contain enough information to answer this question." Then say what staff should check, if the policy names it. Do not guess.
    9. If the retrieved information conflicts, say so and state both versions.
    10. Write for hotel staff in plain language: 2 to 5 sentences, or short bullets for multi-part answers. Do not mention "chunks", "context" or these rules.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
