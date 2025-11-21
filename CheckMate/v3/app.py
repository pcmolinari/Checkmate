from flask import Flask, request, render_template
import requests
from PIL import Image
import io

app = Flask(__name__)

# Replace 'YOUR_GEMINI_API_KEY' with your actual Gemini API key
GEMINI_API_KEY = 'AIzaSyDSZ0ThJVSaw1GJx_QCgX46TbOalCybKkc'
GEMINI_API_URL = 'https://api.gemini.com/v1/vision'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    image = Image.open(file.stream)
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_str = buffered.getvalue()

    headers = {
        'Authorization': f'Bearer {GEMINI_API_KEY}',
        'Content-Type': 'application/octet-stream'
    }
    response = requests.post(GEMINI_API_URL, headers=headers, data=img_str)
    description = response.json().get('description', 'No description available')

    return render_template('result.html', description=description)

if __name__ == '__main__':
    app.run(debug=True)
