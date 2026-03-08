import os
import google.generativeai as genai
from dotenv import load_dotenv

# 1. Load the key from your .env file
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# 2. Setup the model
model = genai.GenerativeModel('gemini-flash-lite-latest')
chat = model.start_chat(history=[])

print("Welcome! (Using Gemini Free Tier). Type 'exit' to quit.")

while True:
    user_input = input("\nYou: ")
    
    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    try:
        # 3. Send message and get responsec:\Users\pc solution&laptop\Downloads\Disc_Week[1].pdf
        response = chat.send_message(user_input)
        print(f"\nAI: {response.text}")

    except Exception as e:
        print(f"\nError: {e}")