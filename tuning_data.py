import google.generativeai as genai
import os
import time
from dotenv import load_dotenv
from tuning_data import training_data 

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print("🚀 Initializing Fine-Tuning Job...")

# Base model specifically for tuning
operation = genai.create_tuned_model(
    display_name="margies-expert-v1",
    source_model='models/gemini-1.5-flash-001-tuning',
    training_data=training_data,
    epoch_count=20, 
    
    batch_size=4,
    learning_rate=0.001,
)

print("⌛ Training in progress... This can take 15-30 minutes.")
# Monitor the progress bar correctly
for status in operation.wait_bar():
    time.sleep(10)

result = operation.result()
print(f"✅ SUCCESS! Your tuned model name is: {result.name}")