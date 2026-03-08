import os
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA

load_dotenv()

# 1. DYNAMIC PATH LOGIC (Fixed from your screenshot)
try:
    current_dir = os.path.dirname(os.path.abspath(_file_))
except NameError:
    current_dir = os.getcwd()

data_folder = os.path.join(current_dir, "brochures")

# 2. LOAD DATA
if not os.path.exists(data_folder):
    print(f"❌ ERROR: Put your PDFs in a folder named 'brochures' inside {current_dir}")
    sys.exit()

print("📖 Reading brochures...")
loader = DirectoryLoader(data_folder, glob="./*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()

# 3. CHUNKING
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(docs)

# 4. VECTOR INDEX (Fixed the 404 error)
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vector_db = FAISS.from_documents(chunks, embeddings)

# 5. INITIALIZE THE TUNED AI
# Once start_tuning.py finishes, replace this with tunedModels/margies-expert-v1
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=vector_db.as_retriever()
)

print("\n✅ SYSTEM READY! Ask about your travel brochures.")
while True:
    query = input("\nQuestion: ")
    if query.lower() in ['exit', 'quit']: break
    response = qa_chain.invoke({"query": query})
    print(f"Answer: {response['result']}")
    