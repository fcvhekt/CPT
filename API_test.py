"""from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "/nfsdata/limingye/model/Qwen2.5-7B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

prompt = "Give me a short introduction to large language model."
messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print(text)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(response)
"""

from openai import OpenAI

client = OpenAI(
    api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',  # 替换为您的令牌
    base_url='https://yeysai.com/v1'
)


messages = [
    {
        "role": "system",
        "content": "你是一个专业的AI助手，能够帮助用户解决各种问题。"
    },
    {
        "role": "user",
        "content": "你好"
    }
]


response = client.chat.completions.create(
    messages=messages,
    model="gemini-2.5-pro"  # 可选模型：gpt-4o, gpt-4o-mini, claude-3-5-sonnet-20241022, llama-3.2-3b-preview 等
).model_dump()

#breakpoint()
print(response['choices'][0]['message']['content'])
print(response)