from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "/home/yyk/yyk03/lmy/midtraining/qwen3-4b-thinking-2507-midtraining-planning-action/global_step_4200"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# prepare the model input
prompt = "A significant change to this award's recipient structure occurred for films produced in the same year as the award ceremony that took place 65 years before the ceremony where the award's name was officially updated to reflect a change in its parent branch. What was this change, and what specific creative role was newly recognized alongside the primary recipient?"
sys_prmp = "content": "# General Objective\n\nYou are given a task; break it down into clear steps and simulate a first-step trajectory that includes both the initial analysis and the first tool call.\n\n## Task Strategy\n\n1. **Analyze the user's request** to clarify the task objective, break it down into clear sub-goals, and arrange them in logical order.\n2. **If the task does not require tool use, think step by step and answer the user directly.**\n3. **If the task requires tool use, develop a concise step-by-step plan** (e.g., 1., 2., 3.), with each step corresponding to a specific sub-goal, obey tool-use guidelines to solve the task.\n4. For the sub-goals can be answered parrallelly, you can call search tool with multiple queries in one step to solve them at the same time.\n5. Do not generate the whole chain of reasoning and the final answer. Generate a single simulated first-step trajectory only.\n\nPlease generate:\n1. Initial problem analysis (problem decomposition, information requirements identification)\n2. First-step action prediction (specific tool invocation or reasoning step)\n\n**Important**: You should not actually call the tool; you just need to return the thought process before the first tool call and the tool along with its parameters that need to be called in the first step. You can not return the result after the first tool call or any subsequent content.\n\nRequirements:\n- Analysis should be in-depth, identifying the core challenges and required information.\n- First action should be specific and explicit, indicating the tool to use and its parameters.\n- Do not generate complete solutions, only the first step of reasoning and tool call.\n\n## Tool-Use Guidelines\n1. **Call only one tool per step**, prioritizing the tool that best advances the current sub-goal.\n2. **After the first tool call, stop responding immediately** and finish the whole reasoning.Do not assume results or continue analysis.\n3. **Do not wait for the tool results**.Immediately terminate reasoning after giving the tool call.\n4.**For the search tool**: You can give queries to the search tool, you can search one goal with multiple different queries at the same time, and you can also search for different goals with different queries at the same time.\n\n\n**Your goal: Generate a first-step trajectory, minimize any unnecessary thinking, provide a detailed problem analysis and decomposition, specify the action (tool call) required for the first step, and then immediately terminate all thought and generation. **\n\n# Tools\n\nYou can call one(first step) function to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"search\", \"description\": \"Perform Google web searches then returns a string of the top search results. Accepts multiple queries.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"array\", \"items\": {\"type\": \"string\", \"description\": \"The search query.\"}, \"minItems\": 1, \"description\": \"The list of search queries.\"}}, \"required\": [\"query\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"visit\", \"description\": \"Visit webpage(s) and return the summary of the content.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"url\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}, \"description\": \"The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs.\"}, \"goal\": {\"type\": \"string\", \"description\": \"The specific information goal for visiting webpage(s).\"}}, \"required\": [\"url\", \"goal\"]}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\n"
messages = [
    {"role": "system", sys_prmp},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=32768
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("thinking content:", thinking_content) # no opening <think> tag
print("content:", content)
