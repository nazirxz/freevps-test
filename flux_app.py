import gradio as gr
import torch
import random
from diffusers import FluxPipeline

print("Loading FLUX.1-dev ...")
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=dtype,
)
pipe.enable_model_cpu_offload()
print("Model ready.")

def generate(prompt, width, height, steps, guidance, seed):
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    gen = torch.Generator("cpu").manual_seed(seed)
    image = pipe(
        prompt=prompt,
        width=int(width),
        height=int(height),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=gen,
    ).images[0]
    return image, seed

demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", lines=3),
        gr.Slider(512, 2048, value=1024, step=64, label="Width"),
        gr.Slider(512, 2048, value=1024, step=64, label="Height"),
        gr.Slider(10, 50, value=4, step=1, label="Steps"),
        gr.Slider(1.0, 10.0, value=0.0, label="Guidance"),
        gr.Number(value=-1, label="Seed (-1 = random)"),
    ],
    outputs=[gr.Image(type="pil", label="Image"), gr.Number(label="Seed used")],
    title="FLUX.1-dev on Colab (G4 / RTX PRO 6000)",
)

url = demo.launch(share=True, prevent_thread_lock=True)
print("SHARE_URL:", url)
