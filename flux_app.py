import gradio as gr
import torch
import random
from diffusers import FluxPipeline, FluxImg2ImgPipeline, StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline

print("Loading FLUX.1-schnell ...")
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=dtype,
)
pipe.enable_model_cpu_offload()
print("t2i ready")

img2img = FluxImg2ImgPipeline.from_pipe(pipe)
img2img.enable_model_cpu_offload()
print("Model ready.")

print("Loading NoobAI-XL (fictional NSFW) ...")
sdxl = StableDiffusionXLPipeline.from_pretrained(
    "ShinoharaHare/WAI-NSFW-illustrious-SDXL-V14.0-V-Prediction",
    torch_dtype=torch.float16,
)
sdxl.enable_model_cpu_offload()
print("NSFW model ready.")

sdxl_img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(sdxl)
sdxl_img2img.enable_model_cpu_offload()
print("NSFW img2img ready.")


def txt2img(prompt, width, height, steps, guidance, seed):
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    p = pipe
    gen = torch.Generator("cpu").manual_seed(seed)
    image = p(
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
    p = img2img
    gen = torch.Generator("cpu").manual_seed(seed)
    out = p(
        prompt=prompt,
        image=image.convert("RGB"),
        strength=float(strength),
        num_inference_steps=int(steps),
        guidance_scale=0.0,
        generator=gen,
    ).images[0]
    return out, seed


def nsfw_gen(prompt, negative, width, height, steps, cfg, seed):
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    gen = torch.Generator("cpu").manual_seed(seed)
    image = sdxl(
        prompt=prompt,
        negative_prompt=negative or None,
        width=int(width),
        height=int(height),
        num_inference_steps=int(steps),
        guidance_scale=float(cfg),
        generator=gen,
    ).images[0]
    return image, seed


def nsfw_edit(image, prompt, negative, strength, steps, cfg, seed):
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    gen = torch.Generator("cpu").manual_seed(seed)
    image = sdxl_img2img(
        prompt=prompt,
        negative_prompt=negative or None,
        image=image.convert("RGB"),
        strength=float(strength),
        num_inference_steps=int(steps),
        guidance_scale=float(cfg),
        generator=gen,
    ).images[0]
    return image, seed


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
    with gr.Tab("NSFW (fictional)"):
        gr.Markdown("Fictional adult characters only. No real-person photos.")
        with gr.Row():
            with gr.Column():
                np_ = gr.Textbox(label="Prompt", lines=3, value="masterpiece, best quality, 1girl, solo, detailed face, dramatic lighting")
                nneg = gr.Textbox(label="Negative prompt", lines=2, value="worst quality, low quality, bad anatomy, watermark")
                with gr.Row():
                    nw = gr.Slider(512, 2048, value=1024, step=64, label="Width")
                    nh = gr.Slider(512, 2048, value=1024, step=64, label="Height")
                with gr.Row():
                    nsteps = gr.Slider(10, 60, value=28, step=1, label="Steps")
                    ncfg = gr.Slider(1.0, 12.0, value=5.0, step=0.5, label="CFG")
                    nseed = gr.Number(value=-1, label="Seed (-1 = random)")
                nbtn = gr.Button("Generate")
            nout = gr.Image(type="pil", label="Image")
    with gr.Tab("NSFW Edit (reference)"):
        gr.Markdown("Fictional/AI images only. Strength: 0.3 subtle → 0.8 total redraw (explicit works best ≥0.6).")
        with gr.Row():
            with gr.Column():
                eref = gr.Image(type="pil", label="Reference (fictional image)")
                eprompt = gr.Textbox(label="Edit prompt", lines=2, value="nude, explicit, masterpiece, best quality, detailed")
                eneg = gr.Textbox(label="Negative", lines=1, value="worst quality, low quality, bad anatomy, watermark")
                with gr.Row():
                    estr = gr.Slider(0.1, 0.95, value=0.7, step=0.05, label="Strength")
                    est2 = gr.Slider(10, 60, value=30, step=1, label="Steps")
                    ecfg = gr.Slider(1.0, 12.0, value=6.0, step=0.5, label="CFG")
                    eseed2 = gr.Number(value=-1, label="Seed (-1 = random)")
                ebtn2 = gr.Button("Edit (NSFW)")
            eout2 = gr.Image(type="pil", label="Result")
    tseed_out = gr.Number(visible=False)
    tbtn.click(txt2img, [tp, tw, th, ts, tg, tseed], [tout, tseed_out])
    ebtn.click(edit_img, [ref, ep, est, est_steps, eseed], [eout, tseed_out])
    nbtn.click(nsfw_gen, [np_, nneg, nw, nh, nsteps, ncfg, nseed], [nout, tseed_out])
    ebtn2.click(nsfw_edit, [eref, eprompt, eneg, estr, est2, ecfg, eseed2], [eout2, tseed_out])

url = demo.launch(share=True, prevent_thread_lock=True)
print("SHARE_URL:", url)
