import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from transformers.image_utils import load_image
from PIL import Image, ImageOps

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
image_path = input("Image path: ")
image = Image.open(image_path)
image = ImageOps.exif_transpose(image)
image = image.convert("RGB")

request = input("Request: ")
#request = "Describe the image"
processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-Instruct")
model = AutoModelForVision2Seq.from_pretrained("HuggingFaceTB/SmolVLM-Instruct", torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2" if DEVICE == "cuda" else "eager",).to(DEVICE)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            #{"type": "image"},
            {"type": "text", "text": request}
        ]
    },
]

image_list = [image]
prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs = processor(text=prompt, images=image_list, return_tensors="pt")
inputs = inputs.to(DEVICE)
generated_ids = model.generate(**inputs, max_new_tokens=200)
generated_texts = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True,)
print(generated_texts[0])
