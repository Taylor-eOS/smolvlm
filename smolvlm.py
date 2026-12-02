import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image, ImageOps

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"
DEFAULT_REQUEST = "Describe the conceptual content in the image."
MAX_NEW_TOKENS = 200
image = None
request = None
processor = None
model = None
inputs = None

def load_image_input():
    global image
    image_path = input("Image path (input.jpg): ") or "input.jpg"
    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

def load_request():
    global request
    request = input("Request (describe): ") or DEFAULT_REQUEST

def load_model():
    global processor, model
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if DEVICE == "cuda" else "eager",
    ).to(DEVICE)

def build_inputs():
    global inputs
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": request}
            ]
        },
    ]
    image_list = [image]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=image_list, return_tensors="pt")
    inputs = inputs.to(DEVICE)

def generate():
    generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
    return generated_texts[0]

def main():
    load_image_input()
    load_request()
    load_model()
    build_inputs()
    print(generate())

if __name__ == "__main__":
    main()
