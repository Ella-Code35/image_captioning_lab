from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

# Load the pretrained processor and model
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Load image
img_path = "Gemini_Generated_Image_1ey8e11ey8e11ey8.png"
image = Image.open(img_path).convert("RGB")

# Prepare inputs
prompt_text = "the image of"
inputs = processor(images=image, text=prompt_text, return_tensors="pt")

# Generate caption
outputs = model.generate(**inputs, max_length=50)

# Decode caption
caption = processor.decode(outputs[0], skip_special_tokens=True)

print("Generated caption:", caption)
