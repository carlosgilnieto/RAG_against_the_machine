import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time


model_name = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = (
    "Answer the question using only the context below, If the context does not contain the answer, say you don’t know.”\n\n"
    "Context:\n"
    "Berlin is the capital of Germany.\n\n"
    "Question:\n"
    "What is the capital of France?"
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
print(text)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
# conduct text completion

start = time.time()
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=100
)
end = time.time()
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

# print("thinking content:", thinking_content)
print("content:", content)
print("time:", end - start, "token/s:", len(output_ids) / (end - start))
