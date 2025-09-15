import google.generativeai as genai
import os
from dotenv import load_dotenv
import google.api_core.exceptions
import google.generativeai.types as genai_types

load_dotenv()

# Load the API key from an environment variable
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("No API key found. Please set the GOOGLE_API_KEY environment variable.")

# Configure the client
genai.configure(api_key=API_KEY)

# Create the model
model = genai.GenerativeModel("gemini-2.5-pro") # or "gemini-2.5-pro" if you have access

# Send a simple prompt
try:
    response = model.generate_content(
        "Hello! Can you tell me a fun fact about space?"
    )
    # Print the output
    print(response.text)
except genai_types.StopCandidateException as e:
    print(f"Response stopped early: {e}")
except google.api_core.exceptions.ResourceExhausted as e:
    print("Quota exceeded. You may have hit the free tier limit. Please check your Google Cloud project billing and quotas. Error: ", e)
except Exception as e:
    print(f"An unexpected error occurred: {e}")
