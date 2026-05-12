import os
from dotenv import load_dotenv
from src.agents import run_synthesizer

# Load .env to get GROQ_API_KEY
load_dotenv()

class MockDoc:
    def __init__(self, content):
        self.page_content = content

def test_synthesizer_fix():
    print("Testing Synthesizer fix for KeyError...")
    query = "What is the limit?"
    docs = [MockDoc("The limit is {min} to {max}.")]
    # This critique contains braces that would have caused a KeyError before the fix
    critique = "You missed the part about {min} and {max}."
    
    try:
        # If the fix works, this should NOT raise a KeyError
        print("Calling run_synthesizer with problematic critique...")
        response = run_synthesizer(query, docs, critique)
        print("Success! No KeyError was raised.")
        print(f"Response: {response[:100]}...")
    except KeyError as e:
        print(f"FAILED: Still getting KeyError: {e}")
    except Exception as e:
        # It's okay if it fails for other reasons (like missing API key in a test env),
        # but it shouldn't fail with KeyError 'min' or 'max'.
        if "min" in str(e) or "max" in str(e):
             print(f"FAILED: KeyError detected in exception: {e}")
        else:
            print(f"Caught other exception (likely API related): {type(e).__name__}: {e}")

if __name__ == "__main__":
    test_synthesizer_fix()
