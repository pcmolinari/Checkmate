import openai
from PIL import Image
import requests
from io import BytesIO

# Replace 'your-api-key' with your actual OpenAI API key
openai.api_key = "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"

def describe_image(image_url):
    response = requests.get(image_url)
    img = Image.open(BytesIO(response.content))

    # Convert image to bytes
    img_byte_arr = BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_bytes = img_byte_arr.getvalue()

    # Use OpenAI's API to create a variation of the image
    response = openai.Image.create_variation(
        image=img_bytes,
        n=1,
        size="1024x1024"
    )

    return response['data']['description']

# Example usage
image_url = 'https://websta.me/wp-content/uploads/2020/09/hat-1-1024x741.jpg'
description = describe_image(image_url)
print(description)
