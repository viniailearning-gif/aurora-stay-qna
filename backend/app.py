
# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Request checking and error handling
# ---------------------------------------------------------

class BadRequest(Exception):
    """Raised when the request body is missing or has invalid values."""


def read_request():
    """
    Reads and checks the JSON body shared by all POST endpoints.

    Returns the query and the generation settings, with defaults for
    anything not sent. Raises BadRequest with a clear message otherwise.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise BadRequest("Send a JSON body, for example {\"query\": \"What is the pet fee?\"}.")

    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        raise BadRequest("'query' is required and must be a non-empty string.")

    k = data.get("k", 2)
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
        raise BadRequest("'k' must be a whole number from 1 to 10.")

    try:
        temperature = float(data.get("temperature", 0.0))
        top_p = float(data.get("top_p", 1.0))
        max_tokens = int(data.get("max_tokens", 512))
    except (TypeError, ValueError):
        raise BadRequest("'temperature', 'top_p' and 'max_tokens' must be numbers.")

    if not 0.0 <= temperature <= 2.0 or not 0.0 < top_p <= 1.0 or not 1 <= max_tokens <= 4096:
        raise BadRequest("Use temperature 0-2, top_p above 0 up to 1, and max_tokens 1-4096.")

    return {
        "query": query.strip(),
        "k": k,
        "model_name": data.get("model_name", "gpt-4o-mini"),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }


@rag_api.errorhandler(BadRequest)
def handle_bad_request(error):
    # The caller sent a missing or invalid value: say what to fix
    return jsonify({"error": str(error)}), 400


@rag_api.errorhandler(404)
def handle_not_found(error):
    return jsonify({"error": "Endpoint not found."}), 404


@rag_api.errorhandler(405)
def handle_wrong_method(error):
    return jsonify({"error": "Method not allowed. The /v1 endpoints accept POST."}), 405


@rag_api.errorhandler(Exception)
def handle_unexpected(error):
    # Anything else (for example the LLM service is unreachable): log it, return a clean message
    rag_api.logger.exception("Request failed")
    return jsonify({"error": "The request could not be completed. Please try again."}), 500


# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    """
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }

    Returns the top-k relevant chunks retrieved from
    the vector store.
    """

    # Read and check the request body
    params = read_request()

    # Retrieve relevant chunks
    chunks = retrieve(
        query=params["query"],
        k=params["k"],
        vectorstore=vectorstore
    )

    # Return the retrieved chunks
    return jsonify({
        "query": params["query"],
        "k": params["k"],
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns both the generated answer and the relevant
    chunks used to generate the answer.
    """

    # Read and check the request body
    params = read_request()

    # Run the complete RAG pipeline
    answer, chunks = rag(vectorstore=vectorstore, **params)

    # Return answer, chunks, and parameters used
    return jsonify({
        **params,
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns only the generated answer.
    """

    # Read and check the request body
    params = read_request()

    # Run the complete RAG pipeline
    generated_answer, _ = rag(vectorstore=vectorstore, **params)

    # Return only the answer
    return jsonify({
        "answer": generated_answer
    })


# ---------------------------------------------------------
# Run the Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(debug=True)
