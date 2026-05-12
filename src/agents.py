from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
import os

def get_llm(model_name="llama-3.1-8b-instant", temperature=0.7):
    """Initializes the Groq LLM with retry logic."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(
        temperature=temperature,
        model_name=model_name,
        groq_api_key=groq_api_key
    )
    # Add retry logic for rate limits (exponential backoff)
    return llm.with_retry(stop_after_attempt=6)

def _format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ==========================================
# Agent Prompts and Execution Functions
# ==========================================

def run_synthesizer(query: str, retrieved_docs: list, previous_critique: str = None) -> str:
    """The Synthesizer analyzes the documents and answers the user's query."""
    llm = get_llm()
    context = _format_docs(retrieved_docs)
    
    system_prompt = (
        "You are the Synthesizer AI. Your job is to answer the user's question "
        "based ONLY on the provided context. If the answer is not in the context, clearly state that you do not know.\n"
        "RESEARCH GRADE REQUIREMENT: For every factual claim you make, you MUST append an exact, word-for-word quote "
        "from the context in parentheses to prove your claim. Example: The sky is blue (\"...sky appears blue...\").\n"
        "Context:\n{context}\n"
    )
    
    if previous_critique:
        # NOTE: Using {previous_critique} as a template variable is SAFER than f-string interpolation
        # as it avoids issues with braces in LLM-generated text.
        system_prompt += "\nYou previously tried to answer, but received this critique:\n{previous_critique}\nRevise your answer to address these flaws, ensuring all claims have exact quotes."
        
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{query}")
    ])
    
    chain = prompt | llm
    
    inputs = {"context": context, "query": query}
    if previous_critique:
        inputs["previous_critique"] = previous_critique
        
    response = chain.invoke(inputs)
    return response.content

def run_skeptic(query: str, retrieved_docs: list, proposed_answer: str) -> str:
    """The Skeptic critiques the Synthesizer's answer to identify flaws."""
    llm = get_llm(temperature=0.3) # Lower temp for more analytical critique
    context = _format_docs(retrieved_docs)
    
    system_prompt = (
        "You are the Skeptic AI. Your job is to critically evaluate a proposed answer "
        "to a user's query against the Source Context. You must act as a peer reviewer.\n"
        "1. First, output a <thinking> ... </thinking> block where you systematically compare the claims in the answer to the Source Context using Chain-of-Thought logic.\n"
        "2. Check if every claim has a valid, word-for-word quote attached. Verify the quotes actually exist in the context.\n"
        "3. After your thinking block, if the answer is 100% accurate, supported by quotes, and misses no vital nuances, output exactly: 'EVALUATION: PERFECT'.\n"
        "4. Otherwise, output a detailed critique of what needs to be fixed, added, or removed.\n"
        "\nSource Context:\n{context}\n"
    )
    
    user_prompt = (
        f"User Query: {query}\n"
        f"Proposed Answer: {proposed_answer}\n\n"
        "Critique this answer:"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{user_prompt}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"context": context, "user_prompt": user_prompt})
    return response.content

def run_judge(query: str, debate_history: str) -> str:
    """The Judge synthesizes the debate history into a final balanced answer."""
    llm = get_llm(temperature=0)
    
    system_prompt = (
        "You are the Meta-Judge AI. Your job is to read an interaction between a Synthesizer and a Skeptic "
        "regarding a user's question, and output a highly structured Research Report.\n"
        "Your final output MUST follow this exact format:\n\n"
        "### Final Conclusion\n"
        "[Your objective answer resolving the issue.]\n\n"
        "### Confidence Score: [number]%\n"
        "[Brief justification for this score. e.g., 100% assigned because the Skeptic immediately verified the quotes. 70% assigned because the context contained contradictions requiring heavy debate.]\n\n"
        "### Debate Overview\n"
        "[If the Skeptic immediately evaluated it as 'PERFECT', state: 'No debate required. The initial synthesis was flawless.' Otherwise, briefly summarize the back-and-forth.]\n"
    )
    
    user_prompt = (
        f"User Query: {query}\n"
        f"Debate History:\n{debate_history}\n\n"
        "Final Judgment:"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{user_prompt}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"user_prompt": user_prompt})
    return response.content
