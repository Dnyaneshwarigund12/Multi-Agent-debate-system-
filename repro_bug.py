from langchain_core.prompts import ChatPromptTemplate

# Scenario 1: Unsafe interpolation (reproduces the error)
# This mimics what happens in src/agents.py
previous_critique = "Your answer should be between {min} and {max} characters."
system_prompt = (
    "You are an assistant.\n"
    "Context: {context}\n"
)
# The fatal line:
system_prompt += f"\nYou received this critique:\n{previous_critique}\nFix it."

print("--- Scenario 1: Attempting to create prompt with unsafe interpolation ---")
try:
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{query}")
    ])
    print("Prompt created (unexpectedly).")
    
    print("\n--- Attempting to invoke Scenario 1 ---")
    # This is where the KeyError happens because ChatPromptTemplate parsed 'min' and 'max' as variables
    prompt.invoke({"context": "some context", "query": "some query"})
except KeyError as e:
    print(f"Caught expected KeyError: {e}")
except Exception as e:
    print(f"Caught unexpected Exception: {type(e).__name__}: {e}")

# Scenario 2: Safe approach (the fix)
print("\n--- Scenario 2: Safe approach using template variables ---")
system_prompt_safe = (
    "You are an assistant.\n"
    "Context: {context}\n"
)
system_prompt_safe += "\nYou received this critique:\n{previous_critique}\nFix it."

try:
    prompt_safe = ChatPromptTemplate.from_messages([
        ("system", system_prompt_safe),
        ("human", "{query}")
    ])
    print("Safe prompt created.")
    
    print("\n--- Attempting to invoke Scenario 2 ---")
    result = prompt_safe.invoke({
        "context": "some context", 
        "query": "some query",
        "previous_critique": previous_critique # Passed as a VALUE, not part of the template string
    })
    print("Safe invoke successful!")
    print(f"Resulting prompt content sample: {result.to_messages()[0].content[:100]}...")
except Exception as e:
    print(f"Safe approach failed: {type(e).__name__}: {e}")
