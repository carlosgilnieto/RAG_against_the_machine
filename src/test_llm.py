import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

from pydantic import BaseModel
# from src.data_models import MinimalSource

class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


model_name = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


source1 = MinimalSource(file_path="data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/fused_batched_moe.py",
                        first_character_index=28416,
                        last_character_index=28975)
source2 = MinimalSource(file_path="data/raw/vllm-0.10.1/vllm/attention/ops/triton_flash_attention.py",
                        first_character_index=13507,
                        last_character_index=13600)
source3 = MinimalSource(file_path="data/raw/vllm-0.10.1/vllm/model_executor/layers/sampler.py",
                        first_character_index=27480,
                        last_character_index=28492)

sources = [source3, source2, source1]

source_txt = ""
# for source in sources:
#     with open(source.file_path, "r") as f:
#         source_txt += f.read()[source.first_character_index:source.last_character_index]

prompt = (
    "Answer the question using only the context below, "
    # "If the context does not contain the answer, say I don’t know.”
    "\n\n"
    "Context:\n"
    f"{source_txt}\n\n"
    "Question:\n"
    "De donde sacas la informacion de que es vLLM?"
)
messages = [
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
print("prompt_len:",len(model_inputs.input_ids[0]))
# conduct text completion

start = time.time()
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=100,
    do_sample=False
)
end = time.time()
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")

# print("thinking content:", thinking_content)
print("content:", content)
print("time:", f"{(end - start):.2f}", "token/s:", f"{(len(output_ids) / (end - start)):.2f}")
