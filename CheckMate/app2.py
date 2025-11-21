import streamlit as st
file = st.file_uploader("Upload a PDF file", type="pdf")
import PyPDF2

# OpenAI API Key
api_key = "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"

if file is not None:
    # Read the PDF file
    pdf_reader = PyPDF2.PdfReader(file)

    
    # Extract the content
    content = ""
    for page in range(len(pdf_reader.pages)):
        content += pdf_reader.pages[page].extract_text()
    # Display the content
    st.write(content)





import streamlit as st
import openai
from PIL import Image

from openai import OpenAI
import os
import google.generativeai as genai
import dotenv


dotenv.load_dotenv()

genai.configure(api_key="AIzaSyDSZ0ThJVSaw1GJx_QCgX46TbOalCybKkc")



generation_config = {
    "temperature": 0.2,
    "top_p": 0.8,
    "top_k": 64,
    "max_output_tokens": 8192,
}

model = genai.GenerativeModel(
    model_name="gemini-1.5-pro",
    generation_config=generation_config,
)


# Streamlit app
st.title("Image Description Generator")
st.write("Upload a JPG image and get a description of it.")

# Image upload
uploaded_file = st.file_uploader("Choose a JPG image...", type="jpg")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    st.write("Generating description...")

    # Chat with files



    prompt_parts = [
        # genai.upload_file("C:/Users/pcmol/OneDrive/Desktop/CV Presentations/My CV Projects/academic/portfolio06.jpg"),
        genai.upload_file(uploaded_file),
        "What do you see in the image."
    ]

    response = model.generate_content(prompt_parts)

    try:
        print(response.text)
        st.write(response.text)

    except Exception as e:
        print("Exception:\n", e, "\n")
        print("Response:\n", response.candidates)