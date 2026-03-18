"""Gradio app for generating image captions with a pretrained BLIP model."""

import gradio as gr
import numpy as np
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

# Load the pretrained processor and model
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)


def generate_image_caption(input_image: np.ndarray):
    """Generate a caption for an input image from the Gradio interface."""
    # Convert numpy array to PIL Image and convert to RGB
    raw_image = Image.fromarray(input_image).convert("RGB")
    inputs = processor(raw_image, return_tensors="pt")

    # Generate a caption for the image
    out = model.generate(**inputs, max_length=50)

    # Decode the generated tokens to text
    caption = processor.decode(out[0], skip_special_tokens=True)
    
    return caption


iface = gr.Interface(
    fn=generate_image_caption,
    inputs=gr.Image(),
    outputs="text",
    title="Lumina Vision Caption Lab",
    description=(
        "A local image captioning experiment for exploring scene "
        "interpretation and visual storytelling prompts."
    ),
)

iface.launch()
