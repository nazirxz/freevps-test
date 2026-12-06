import gradio as gr
import torch
import random
from diffusers import FluxPipeline, FluxImg2ImgPipeline

from diffusers import FluxTransformer2DModel
from transformers import T5EncoderModel, BitsAndBytesConfig

print("Loading FLUX.1 ...")
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
quant = BitsAndBytesConfig(load_in_8bit=True)
txt = T5EncoderModel.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    subfolder="text_encoder_2",
    torch_dtype=dtype,
    quantization_config=quant,
)
tr = FluxTransformer2DModel.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    subfolder="transformer",
    torch_dtype=dtype,
    quantization_config=quant,
)
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=dtype,
    text_encoder_2=txt,
    transformer=tr,
)
pipe.enable_model_cpu_offload()
print("t2i ready")

img2img = FluxImg2ImgPipeline.from_pipe(pipe)
img2img.enable_model_cpu_offload()
print("Model ready.")


def txt2img(prompt, width, height, steps, guidance, seed):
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


def edit_img(image, prompt, strength, steps, seed):
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    gen = torch.Generator("cpu").manual_seed(seed)
    out = img2img(
        prompt=prompt,
        image=image.convert("RGB"),
        strength=float(strength),
        num_inference_steps=int(steps),
        guidance_scale=0.0,
        generator=gen,
    ).images[0]
    return out, seed


with gr.Blocks(title="FLUX.1 on Colab") as demo:
    gr.Markdown("# FLUX.1-schnell on Colab\nCreate from text, or upload a reference image and edit it.")
    with gr.Tab("Text to Image"):
        with gr.Row():
            with gr.Column():
                tp = gr.Textbox(label="Prompt", lines=3, value="a beautiful portrait photo of a woman, soft light")
                with gr.Row():
                    tw = gr.Slider(512, 2048, value=1024, step=64, label="Width")
                    th = gr.Slider(512, 2048, value=1024, step=64, label="Height")
                with gr.Row():
                    ts = gr.Slider(1, 50, value=4, step=1, label="Steps (schnell: 4)")
                    tg = gr.Slider(0.0, 10.0, value=0.0, step=0.5, label="Guidance (schnell: 0)")
                    tseed = gr.Number(value=-1, label="Seed (-1 = random)")
                tbtn = gr.Button("Generate")
            tout = gr.Image(type="pil", label="Image")
    with gr.Tab("Edit Image (reference)"):
        with gr.Row():
            with gr.Column():
                ref = gr.Image(type="pil", label="Reference image (upload)")
                ep = gr.Textbox(label="Edit prompt", lines=2, value="change the outfit color to red")
                est = gr.Slider(0.1, 0.95, value=0.6, step=0.05, label="Strength (low=subtle, high=big change)")
                with gr.Row():
                    est_steps = gr.Slider(4, 50, value=12, step=1, label="Steps")
                    eseed = gr.Number(value=-1, label="Seed (-1 = random)")
                ebtn = gr.Button("Edit")
            eout = gr.Image(type="pil", label="Result")
    tseed_out = gr.Number(visible=False)
    tbtn.click(txt2img, [tp, tw, th, ts, tg, tseed], [tout, tseed_out])
    ebtn.click(edit_img, [ref, ep, est, est_steps, eseed], [eout, tseed_out])

url = demo.launch(share=True, prevent_thread_lock=True)
print("SHARE_URL:", url)
