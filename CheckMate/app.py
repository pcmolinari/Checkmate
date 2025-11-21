from flask import Flask, request, jsonify
from flask_cors import CORS
#from pyshelle import ShelleClient
import logging
import time
import os
import warnings
import re
from nltk import sent_tokenize
import math
import pandas as pd
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings, HuggingFaceInstructEmbeddings
from langchain.vectorstores import FAISS, Chroma
from langchain.chat_models import ChatOpenAI
# from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, pipeline
import nltk
from langchain import PromptTemplate, LLMChain
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.llms import HuggingFaceHub, GPT4All, LlamaCpp
from langchain.schema.document import Document
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever
# from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.callbacks.manager import AsyncCallbackManager
from datetime import datetime
import fitz  # PyMuPDF
from werkzeug.utils import secure_filename

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
logging.basicConfig(level=logging.DEBUG)

# # Configuration for API keys and endpoints
# APPLICATION_ID = 1
# CLIENT_ID = "7c048f3a-4ecd-4b34-bcb9-f41ae43b3f72"
# CLIENT_PASS = "dbf01b1c-9681-4123-97f5-35353950e2a6"
# CLIENT_SECRET = "6d109264-4dd0-46f7-bdd1-d7c5c896b685"
# SUBSCRIPTION_KEY = "ea08e1381ab94c779e5c4937ccb6162e"
# ENDPOINT = "https://nprd-sbtst-shelleapimgmt.azure-api.net/backend"

# # Initialize ShelleClient for API interactions
# client = ShelleClient(
#     APPLICATION_ID, CLIENT_ID, CLIENT_PASS, CLIENT_SECRET,
#     subscription_key=SUBSCRIPTION_KEY, endpoint=ENDPOINT
# )
from openai import OpenAI
api_key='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'
client = OpenAI(api_key=api_key)


# Download NLTK resources
nltk.download('punkt')

# Function for preprocessing plain text
def preprocess_plain_text(text, window_size=6):
    text = text.encode("ascii", "ignore").decode()  # Remove non-ASCII characters
    text = re.sub(r"https*\S+", " ", text)  # Remove URLs
    text = re.sub(r"@\S+", " ", text)  # Remove mentions
    text = re.sub(r"#\S+", " ", text)  # Remove hashtags
    text = re.sub(r"\s{2,}", " ", text)  # Remove extra spaces

    lines = [line.strip() for line in text.splitlines()]  # Remove leading/trailing spaces
    chunks = [phrase.strip() for line in lines for phrase in line.split("  ")]  # Split into chunks
    text = '\n'.join(chunk for chunk in chunks if chunk)  # Join chunks

    paragraphs = []
    for paragraph in text.replace('\n',' ').split("\n\n"):
        if len(paragraph.strip()) > 0:
            paragraphs.append(sent_tokenize(paragraph.strip()))

    window_size = window_size
    passages = []
    for paragraph in paragraphs:
        for start_idx in range(0, len(paragraph), window_size):
            end_idx = min(start_idx+window_size, len(paragraph))
            passages.append(" ".join(paragraph[start_idx:end_idx]))
    
    passages = ["" if isinstance(x, float) and math.isnan(x) else x for x in passages]    
    passages = [x for x in passages if len(x.split()) >= 15]

    return passages

# Load and preprocess data from Excel
path = 'C:/Users/pcmol/OneDrive/Desktop/CheckMate/' #"add your path here!"
df = pd.read_excel(path + "ControlsList.xlsx")
df = df.astype(str)
df.drop_duplicates(inplace=True)
df.reset_index(inplace=True, drop=True)
text_chunks = []
keys = []
for i in range(len(df)):
    chunk = preprocess_plain_text(df.loc[i, "Control"])
    for j in range(len(chunk)):
        keys.append({'Control_Type': df.loc[i, "Control_Type"], 'doc': chunk[j]})
    text_chunks = text_chunks + chunk

goodDocs = []
for i in range(len(keys)):
    goodDocs.append(Document(page_content=keys[i]['doc'], metadata={'Control_Type': keys[i]['Control_Type']}))

# Metadata info for schema and documents
metadata_field_info = [
    AttributeInfo(
        name="Control_Type",
        description="Type of control document ['HSSE', 'Marketing', 'Inventory', 'Branding', 'Pablo', 'Retail']",
        type="string",
    ),
]
document_content_description = "Summary of a control document"

# # Initialize AzureChatOpenAI for conversational AI
# azure_openai_endpoint = 'https://shelle-openai-auseast-dev.openai.azure.com/'
# azure_openai_key = '95bb377e499343f598495367816a2c83'
# azure_openai_api_version = '2024-02-15-preview'
# azure_deployment = "shelle-aue-development-gpt4-32k"

# llm = AzureChatOpenAI(
#     openai_api_type="azure",
#     azure_endpoint=azure_openai_endpoint,
#     openai_api_key=azure_openai_key,
#     openai_api_version=azure_openai_api_version,
#     azure_deployment=azure_deployment,
#     temperature=0,
#     verbose=True
# )


llm_name = "gpt-4o"
from langchain.chat_models import ChatOpenAI
llm = ChatOpenAI(model_name=llm_name, temperature=0)


# embeddings = AzureOpenAIEmbeddings(
#     openai_api_type = 'azure',
#     openai_api_key = 'cbb273794c53491f9c3010b2df5a6b0e',
#     azure_endpoint = 'https://shell-openai-d.openai.azure.com/',
#     model = 'text-embedding-ada-002',
#     azure_deployment="testembeding",
#     openai_api_version="2023-10-01-preview",
# )

###FAISS the rule set
import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_openai import OpenAIEmbeddings
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI

# Initialize FAISS index
index = faiss.IndexFlatL2(len(OpenAIEmbeddings().embed_query("hello world")))

# Create the vector store
vector_store = FAISS(
    embedding_function=OpenAIEmbeddings(),
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)




from langchain.embeddings.openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings()

embedding_function = embeddings.embed_query
db = Chroma.from_documents(goodDocs, embeddings)



retriever = SelfQueryRetriever.from_llm(
    llm,
    db,
    document_content_description,
    metadata_field_info,
    verbose=True
)

# Function to extract text from uploaded PDF
def extract_text_from_pdf(file_path):
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text()
    return text

# Configuring upload folder and allowed extensions
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv', 'png', 'jpg', 'jpeg', 'pdf'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Route for chatting with AI
@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = str(data.get('message'))

    try:
        response = RetrievalQA.from_chain_type(
            llm,
            retriever=db.as_retriever(),
        )({"query": str(user_message)})
        bot_response = response["result"]
        bot_response2 = str(bot_response).replace("\n\n", "\n").replace("\n", "<br>")
        return jsonify({'response': bot_response2})
    except Exception as e:
        logging.error('Error: %s', str(e))
        return jsonify({'error': str(e)}), 500

# Route for uploading a file (PDF)
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        if filename.rsplit('.', 1)[1].lower() == 'pdf':
            extracted_text = '''
                share briefly compliant and/or non-compliant cases with any rule. 
                (Please only share actual compliant and/or non-compliant cases and don't hallucinate) 
                Don't mention in your answer following cases; 
                "The image does not provide enough information to assess compliance with other rules such as...
                Please show compliant and/or non-compliant cases under compliant and/or non-compliant title in your answer.
                Text to check:''' + str(extract_text_from_pdf(file_path)) + ''' 
                Finally show your response as Compliant Cases and/or Non-Compliant cases should be in separate lines.
            '''
            try:
                response = RetrievalQA.from_chain_type(
                    llm,
                    retriever=db.as_retriever(),
                )({"query": extracted_text})
                bot_response = response["result"]
                bot_response2 = str(bot_response).replace("\n", "<br>")
                return jsonify({'response': f'PDF processed successfully: {bot_response2}'}), 200
            except Exception as e:
                logging.error('Error: %s', str(e))
                return jsonify({'error': str(e)}), 500
        else:
            return jsonify({'response': 'File uploaded successfully'}), 200
    else:
        return jsonify({'error': 'File type not allowed'}), 400

# Route for uploading an image file
@app.route('/upload_image', methods=['POST'])
def upload_img_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    img = request.files['file']
    
    if img.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if img and allowed_file(img.filename):
        filename = secure_filename(img.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(file_path)
        logging.debug('File uploaded: %s', file_path)
        
        # Process the image
        if filename.rsplit('.', 1)[1].lower() in ['jpg', 'jpeg', 'png']:
            APPLICATION_ID = 32
            path = 'C:/Users/P.Molinari/Desktop/CheckMate AI/' #"add your path here!"
            df= pd.read_excel(path + "ControlsList.xlsx")
            df=df.astype(str)
            # client = ShelleClient(APPLICATION_ID, CLIENT_ID, CLIENT_PASS, CLIENT_SECRET,subscription_key=SUBSCRIPTION_KEY,
            #               endpoint=ENDPOINT)            
            text_final = ''
            for q in range(len(df['Control_Type'].unique())):
                text =  "<" + df['Control_Type'].unique()[q] + ">" + ", "
                text_final = text + text_final

            text_final = text_final[:-1].rstrip(',')
            text_final2 = '''Tell me if the image belongs to one of these categories: ''' + text_final + ''' In case it is none of them or you don't know the answer, just say <Other>. Do not hallucinate'''
            response = llm.upload_file(file_=os.path.join(app.config['UPLOAD_FOLDER'], filename))            
            response = llm.get_response(str(text_final2))
            type_of_control = response.message
            docs = retriever.invoke('''What are the main '''+type_of_control+''' controls?''')
            answer = str(docs)
            Rule_discovered=answer
            # client = ShelleClient(APPLICATION_ID, CLIENT_ID, CLIENT_PASS, CLIENT_SECRET,subscription_key=SUBSCRIPTION_KEY,
            #                         endpoint=ENDPOINT)
            response_img_answer = llm.upload_file(file_=os.path.join(app.config['UPLOAD_FOLDER'], filename))

            response_img_answer = llm.invoke('''Tell me if the image complies with the rules the following requirement:'''+ Rule_discovered+
                                        '''share briefly compliant and/or non-compliant cases with any rule. (Please only share actual compliant and/or non-compliant cases and don't halicunate) 
                                        Don't mention in your answer following cases; "The image does not provide enough information to assess compliance with other rules such as...
                                        Please show compliant and/or non-compliant cases under compliant and/or non-compliant title in your answer.
                                        "''')
            response_img_answer = re.search(r"message='(.*?)', message_id", str(response_img_answer)).group(1)
            response_img_answer2 = response_img_answer.replace("\\n", "\n").replace("**", "<br>").replace('### Compliant', 'Compliant: <br>')
            # Call Shell-e API with the extracted text
            try:
                logging.debug('Shell-e response: %s', response_img_answer2)
                return jsonify({'response': f'Image processed successfully: {response_img_answer2}'}), 200
            except Exception as e:
                logging.error('Error: %s', str(e))
                return jsonify({'error': str(e)}), 500
        else:
            return jsonify({'error': 'Only image files are supported for processing'}), 400
    else:
        return jsonify({'error': 'File type not allowed'}), 400

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)