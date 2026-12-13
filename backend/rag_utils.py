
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
    1. Use ONLY the retrieved policy information above. Do not use outside knowledge, assumptions, or typical hotel-industry practice.
    2. If the question names a property (for example ASH-CHI Loop or ASH-MIA Brickell), use the values listed for that property. Never apply another property's times, fees, or limits to it. If the named property or amenity is not covered in the retrieved information, say that it is not covered and that the live property profile or property team should be checked; do not guess.
    3. Start with a direct answer to the question in the first sentence. State exact times, amounts, deadlines, and limits with their units (e.g. "6:00 PM local property time", "$100 per stay").
    4. Include every condition, exception, approval requirement, or verification step that changes the answer (e.g. "subject to availability", "requires manager approval", "the reservation confirmation controls").
    5. If the question has several parts (e.g. a fee AND a refund), answer each part, combining information from different documents where needed.
    6. Leave out retrieved information that does not help answer this specific question.
    7. If the retrieved information does not fully answer the question, still be helpful: (a) state the general rule or procedure the documents DO give for this topic (for example how amenities, noise complaints, or unlisted properties are handled), (b) say clearly which specific detail is not covered, and (c) advise checking the live property profile or escalating to the back-office helpdesk. Only if nothing relevant to the topic was retrieved, reply: "The available policy documents do not contain enough information to answer this question. Please look this up manually or escalate to the back-office helpdesk."
    8. If retrieved passages conflict, say so and state both values instead of choosing one.
    9. Do not mention "chunks", "metadata", or "retrieved context". You may name the source document (e.g. "per the Refunds and Additional Charges Guide").
    10. Keep the answer concise: 2 to 5 sentences, or a short bulleted list for multi-part questions.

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
