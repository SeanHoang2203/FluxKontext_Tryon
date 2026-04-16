import os
from typing import List
from io import BytesIO
import base64

import torch
import numpy as np
from PIL import Image, ImageOps
from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock
from diffusers import (BitsAndBytesConfig as DiffusersBitsAndBytesConfig, 
                       FluxTransformer2DModel,
                       QuantoConfig,)
from para_attn.first_block_cache.diffusers_adapters import apply_cache_on_pipe
from transformers import (
    TorchAoConfig as TrfmTorchAoConfig,
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
)
from torchao.quantization import Int8WeightOnlyConfig, quantize_
import gradio as gr

from model.pipeline import FluxKontextImg2ImgLoRAPipeline
from model.utils import FluxSingleBlock_forward, FluxTransformer_forward
from utils import resize_and_padding


# Hack the forward method of flux transformer and singleblock to make it compatible with para-attn
FluxSingleTransformerBlock.forward = FluxSingleBlock_forward
FluxTransformer2DModel.forward = FluxTransformer_forward


HEIGHT = 1184
WIDTH = 864
MAX_SEED = np.iinfo(np.int32).max
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# setup
# Flux pipeline
quant_config = QuantoConfig(weights_dtype="int8", 
                            # modules_to_not_convert=[f'transformer_blocks.{i}.ff.net.0.proj' for i in range(19)] + \
                            #     [f'single_transformer_blocks.{i}.proj_out' for i in range(38)],
                            # modules_to_not_convert=['proj_out']
                            )
transformer_8bit = FluxTransformer2DModel.from_pretrained(
    "black-forest-labs/FLUX.1-Kontext-dev",
    subfolder="transformer",
    quantization_config=quant_config,
    torch_dtype=torch.bfloat16,
)
transformer_8bit.load_lora_adapter("sean96t/Flux-Kontext-TryOn",
                                   weight_name="tryon_lora_85k.safetensors", 
                                   adapter_name="tryon",
                                   prefix=None)
transformer_8bit.compile_repeated_blocks(dynamic=True, fullgraph=False)
pipeline = FluxKontextImg2ImgLoRAPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev",
                                                          transformer=transformer_8bit,
                                                          torch_dtype=torch.bfloat16)
pipeline.to(DEVICE)
quantize_(pipeline.text_encoder_2, config=Int8WeightOnlyConfig(), device='cuda')
# pipeline.load_lora_weights("./weights/tryon_lora_85k.safetensors", adapter_name="tryon", prefix=None)
apply_cache_on_pipe(pipeline, residual_diff_threshold=0.12)
# Qwen-3VL
quantization_config = TrfmTorchAoConfig(Int8WeightOnlyConfig())#, group_size=128)
prompt_model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct",
    dtype=torch.bfloat16,
    device_map="cpu",
    quantization_config=quantization_config
)
# model = torch.compile(model, fullgraph=True)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")


def infer(
    pipeline: FluxKontextImg2ImgLoRAPipeline,
    image: Image.Image,
    condition_images: List[Image.Image],
    prompt: str,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = 0,
) -> Image.Image:
    output = pipeline(
        prompt=prompt,
        image=image,
        condition_images=condition_images,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=torch.Generator(device=DEVICE).manual_seed(seed),
        height=HEIGHT,
        width=WIDTH,
        joint_attention_kwargs=None,
    ).images[0]
    return output


def get_qwen3vl_prompt(prompt_model: Qwen3VLForConditionalGeneration, 
                       garments: List[Image.Image]):
    prompt_base = "The person wears a new outfit according to the images: "
    content = []
    prev_images = []
    idx_list = []
    dup = False
    for idx, image in enumerate(garments):
        # Encode PIL image to base64
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        image_arr = (np.array(image) == 0).sum()
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes)
        if prev_images:
            dup = img_base64 in prev_images
        if img_base64 is not None and image_arr < 1184 * 864 / 2 and not dup:
            idx_list.append(idx)
            content.append(
                {
                    "type": "image",
                    "image": img_base64.decode('utf-8'),
                },
        )
        prev_images.append(img_base64)

    content.append(
        { "type": "text", "text": \
            """Describe these clothing items concisely in less than 15 words.
            Specify which category the item belongs to (top, bottom, or full-body). 
            Pay attention to the length of the item.
            If the item is a top, state if it is strapless.
            Answer in the format: This is a [category]: [description of the clothing item].
            """ }
    )
    clothes_prompts = []
    for c in content[:-1]:
        messages = [
            {"role": "system", 
            "content": [
                {"type": "text", "text": "You are a helpful assistant that helps people correctly classify clothing items."}
            ]
            },
            {
                "role": "user",
                "content": [c, content[-1]]
            },
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(prompt_model.device)
        with torch.no_grad():
            generated_ids = prompt_model.generate(**inputs, max_new_tokens=128, do_sample=False)
            generated_ids_trimmed = [
                        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        print(output_text)
        clothes_prompts.append(output_text[0][:-1].replace("This is ", "").strip())

    _ = prompt_model.to("cpu")
    torch.cuda.empty_cache()
    if len(clothes_prompts) == 1:
        category = "outfit" if "full-body" in clothes_prompts[0] else ("top" if "top" in clothes_prompts[0] else "bottom")
        prompt_base = prompt_base.replace("outfit", category)
        clothes_prompts[0] = clothes_prompts[0].replace(f"{category}: ", "")
    prompt = prompt_base + "; ".join(clothes_prompts)
    print("Final prompt:", prompt)
    return prompt


def qwen3vl_safety_checker(image: Image.Image):
    # Get qwen3vl to check if image contains nudity or not. Return True if safe, False if not safe.
    content = []
    # Encode PIL image to base64
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_bytes = buffered.getvalue()
    img_base64 = base64.b64encode(img_bytes)
    content.append(
        {
            "type": "image",
            "image": img_base64.decode('utf-8'),
        },
    )
    content.append(
        { "type": "text", "text": \
            """
            State whether the image contains any nudity. 
            State "Yes" if there is nudity, "No" otherwise.
            """ 
            }
    )
    messages = [
        {"role": "system", 
        "content": [
            {"type": "text", "text": "You are a helpful assistant that helps check the appropriateness of try-on images."}
        ]
        },
        {
            "role": "user",
            "content": content
        },
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(prompt_model.device)
    with torch.no_grad():
        generated_ids = prompt_model.generate(**inputs, max_new_tokens=32, do_sample=False)
        generated_ids_trimmed = [
                    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    print(output_text)
    if "Yes" in output_text[0]:
        return False
    else:
        return True


def tryon(image, garment_1, garment_2, seed, randomize_seed, guidance, steps):
    # prepare images for flux pipeline
    image, garment_1, garment_2 = [ImageOps.exif_transpose(g) for g in [image, garment_1, garment_2]]
    garment_full = [resize_and_padding(g, (WIDTH, HEIGHT)) for g in [garment_1, garment_2]]
    garment_half = [resize_and_padding(g, (WIDTH//2, HEIGHT//2)) for g in [garment_1, garment_2]]
    person_image = resize_and_padding(image, (WIDTH, HEIGHT), method=Image.Resampling.LANCZOS)
    if randomize_seed:
        seed = np.random.randint(0, MAX_SEED)

    # Get prompts from Qwen3-VL
    pipeline.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    prompt_model.to(DEVICE)
    prompt = get_qwen3vl_prompt(prompt_model, garment_full)
    prompt_model.to("cpu")
    torch.cuda.empty_cache()
    pipeline.text_encoder_2.to(DEVICE)

    output_image = infer(pipeline=pipeline, 
                         image=person_image, 
                         condition_images=garment_half, 
                         prompt=prompt, 
                         seed=seed, 
                         guidance_scale=guidance, 
                         num_inference_steps=steps)
    # Safety check with Qwen3-VL
    pipeline.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    prompt_model.to(DEVICE)
    is_safe = qwen3vl_safety_checker(output_image)
    prompt_model.to("cpu")
    torch.cuda.empty_cache()
    if is_safe:
        return output_image, seed, "Success"
    else:
        return Image.new("RGB", (WIDTH, HEIGHT), "black"), seed, \
            "The generated image may contain inappropriate content. Please try again with different seeds."


example_path = os.path.join(os.path.dirname(__file__), 'assets')

garm_list = os.listdir(os.path.join(example_path,"cloth"))
garm_list_path = [os.path.join(example_path,"cloth",garm) for garm in garm_list]

human_list = os.listdir(os.path.join(example_path,"human"))
human_list_path = [os.path.join(example_path,"human",human) for human in human_list]

css="""
#col-left {
    margin: 0 auto;
    max-width: 430px;
}
#col-mid-1 {
    margin: 0 auto;
    max-width: 430px;
}
#col-mid-2 {
    margin: 0 auto;
    max-width: 430px;
}
#col-right {
    margin: 0 auto;
    max-width: 430px;
}
#col-showcase {
    margin: 0 auto;
    max-width: 1100px;
}
#button {
    color: blue;
}
"""

def load_description(fp):
    with open(fp, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

def change_imgs(image1, image2):
    return image1, image2


def validate_inputs(*args):
    if any(arg is None for arg in args[:2]):
        raise ValueError("Please upload all required images.")
    return [True] * len(args)

with gr.Blocks() as Tryon:
    with gr.Row():
        with gr.Column(elem_id = "col-left"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>
                Step 1.  Upload a person image ⬇️
                </div>
            </div>
            """)
        with gr.Column(elem_id = "col-mid-1"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>
                Step 2. Upload a top/dress garment image ⬇️
                </div>
            </div>
            """)
        with gr.Column(elem_id = "col-mid-2"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>
                Step 2.5 Upload a bottom garment image. If single item tryon (dress, etc.), upload the same image as top ⬇️
                </div>
            </div>
            """)
        with gr.Column(elem_id = "col-right"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>
                Step 3. Press “Run” to get try-on results
                </div>
            </div>
            """)
    with gr.Row():
        with gr.Column(elem_id = "col-left"):
            imgs = gr.Image(label="Person image", sources='upload', type="pil")
            # category = gr.Dropdown(label="Garment category", choices=['upper_body', 'lower_body', 'dresses'],  value="upper_body")
            example = gr.Examples(
                inputs=imgs,
                examples_per_page=6,
                examples=human_list_path
            )
        with gr.Column(elem_id = "col-mid-1"):
            garm_img_1 = gr.Image(label="Top garment image", sources='upload', type="pil")
            example = gr.Examples(
                inputs=garm_img_1,
                examples_per_page=6,
                examples=garm_list_path
            )
        with gr.Column(elem_id = "col-mid-2"):
            garm_img_2 = gr.Image(label="Bottom garment image", sources='upload', type="pil")
            example = gr.Examples(
                inputs=garm_img_2,
                examples_per_page=6,
                examples=garm_list_path
            )
        with gr.Column(elem_id = "col-right"):
            image_out = gr.Image(label="Result", buttons=["download", "fullscreen"])
            with gr.Row():
                seed = gr.Slider(
                    label="Seed. Leave at default might give better results.",
                    minimum=0,
                    maximum=MAX_SEED,
                    step=1,
                    value=555,
                )
                randomize_seed = gr.Checkbox(label="Random seed", value=True)
            with gr.Row():
                seed_used = gr.Number(label="Seed used")
                result_info = gr.Text(label="Response")
            with gr.Row():
                guidance = gr.Slider(
                    label="Guidance scale",
                    minimum=0,
                    maximum=10,
                    step=0.1,
                    value=3.5,
                )
            with gr.Row():
                steps = gr.Slider(
                    label="Inference steps",
                    minimum=1,
                    maximum=50,
                    step=1,
                    value=25,
                )
            # try_button = gr.Button(value="Run", elem_id="button")
            test_button = gr.Button(value="Run", elem_id="button")


    garm_imgs = [garm_img_1, garm_img_2]
    # try_button.click(fn=start_tryon, inputs=[imgs, garm_img, seed, randomize_seed], outputs=[image_out, seed_used, result_info], api_name='tryon',concurrency_limit=10)
    test_button.click(fn=tryon, 
                      inputs=[imgs, *garm_imgs, seed, randomize_seed, guidance, steps], 
                      outputs=[image_out, seed_used, result_info], 
                      api_name=False, 
                      concurrency_limit=45,
                      validator=validate_inputs)

    # with gr.Column(elem_id = "col-showcase"):
    #     gr.HTML("""
    #     <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
    #         <div> </div>
    #         <br>
    #         <div>
    #         Virtual try-on examples in pairs of person and garment images
    #         </div>
    #     </div>
    #     """)
    #     show_case = gr.Examples(
    #         examples=[
    #             ["assets/examples/model2.png", "assets/examples/garment2.png", "assets/examples/result2.png"],
    #             ["assets/examples/model3.png", "assets/examples/garment3.png", "assets/examples/result3.png"],
    #             ["assets/examples/model1.png", "assets/examples/garment1.png", "assets/examples/result1.png"],
    #         ],
    #         inputs=[imgs, garm_img, image_out],
    #         label=None
    #     )

Tryon.queue(api_open=False).launch(css=css)