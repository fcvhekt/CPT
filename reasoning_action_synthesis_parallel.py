import json
import time
from openai import OpenAI
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from tqdm import tqdm
import os
import threading

# 全局API配置（将在子进程中重新初始化）
API_KEY = "sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U"
BASE_URL = "https://yeysai.com/v1"
MODEL = "deepseek-v3.2-exp-thinking"


class ReasoningActionGenerator:
    def __init__(self, api_key, base_url):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = MODEL
        
    def call_gemini_api(self, messages, max_retries=5):  # 增加重试次数
        """调用Gemini API，包含重试机制和等待机制"""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=messages,
                    model=self.model,
                    temperature=1,
                    max_tokens=10000
                ).model_dump()
                thinking = response['choices'][0]['message'].get("reasoning_content", "")
                content = response['choices'][0]['message']['content']
                return thinking, content
            except Exception as e:
                wait_time = 2 ** attempt + 5  # 指数退避 + 基础等待时间
                print(f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {e}，等待 {wait_time} 秒后重试")
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    print(f"所有重试均失败: {e}")
                    return None

    def call_gpt4o_api(self, messages, max_retries=5):  # 增加重试次数
        """调用Gemini API，包含重试机制和等待机制"""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=messages,
                    model=self.model,
                    temperature=0,
                    max_tokens=10000
                ).model_dump()
                content = response['choices'][0]['message']['content']
                return content
            except Exception as e:
                wait_time = 2 ** attempt + 5  # 指数退避 + 基础等待时间
                print(f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {e}，等待 {wait_time} 秒后重试")
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    print(f"所有重试均失败: {e}")
                    return None
    
    def generate_step1_reasoning(self, question):
        """第一步：生成初步推理和答案A1"""
        try:
            system_prompt = """You are a professional AI assistant capable of helping users solve a wide range of problems."""

            user_prompt = f"""\
I will give you a question,your task is to analyze complex questions and generate preliminary reasoning and answers based on your internal knowledge.

Instructions:
1. Break down the question into multiple sub-questions
2. For each sub-question, generate reasonable speculations and answers based on your knowledge
3. Produce a preliminary answer A1
4. Do NOT invoke any external tools or mention tool usage
5. Provide detailed reasoning for each step
            
Question: {question}

Please analyze this question and provide your preliminary reasoning and answer."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            thinking, content = self.call_gemini_api(messages)
            messages.append({"role":"assistant","content":content})
            return thinking, content, messages
        except Exception as e:
            print(f"生成第一步推理时出错: {e}")
            return None
    
    def generate_step2_reasoning(self, question, knowledge_list, step1_output, messages):
        """第二步：基于知识修正答案，生成最终答案A2"""
        try:
            knowledge_text = "\n".join([f"- {knowledge}" for knowledge in knowledge_list])
            
            user_prompt = f"""\
Now I will give you the relevant knowledge list to help you solve the question. Your task is to refine preliminary answers based on provided knowledge and generate final answers with complete reasoning chains.

Instructions:
1. Review the preliminary answer and reasoning
2. Use the provided knowledge to correct any logical errors
3. Generate a refined final answer A2 with detailed reasoning
4. Do NOT invoke any external tools
5. Ensure your final reasoning is logically sound and based on the provided knowledge

Relevant Knowledge:
{knowledge_text}

Please refine the preliminary answer using the provided knowledge and generate your final reasoning and answer (A2)."""

            messages.append({"role": "user", "content": user_prompt})

            thinking, content = self.call_gemini_api(messages)
            return thinking, content
        except Exception as e:
            print(f"生成第二步推理时出错: {e}")
            return None
    
    def judge_reasoning_quality(self, question, ground_truth, final_answer):
        """LLM-as-Judge: 评估生成的答案是否与标准答案一致"""
        try:
            system_prompt = """You are an expert evaluator. Your task is to judge whether a generated answer aligns with the ground truth answer.

Evaluation Criteria:
- Semantic alignment: Does the generated answer convey the same meaning as the ground truth?
- Completeness: Does it fully address the question?
- Accuracy: Is the information factually correct?

Respond with ONLY a JSON object in this exact format:
{
    "alignment_score": 0-100,
    "is_aligned": true/false,
    "reasoning": "brief explanation of your judgment"
}

The threshold for 'is_aligned' should be alignment_score >= 80."""

            user_prompt = f"""Question: {question}

Ground Truth Answer: {ground_truth}

Generated Final Answer: {final_answer}

Please evaluate whether the generated answer is semantically aligned with the ground truth."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            content = self.call_gpt4o_api(messages)
            return content
        except Exception as e:
            print(f"LLM-as-Judge评估时出错: {e}")
            return None
    
    def parse_judgment(self, judgment_text):
        """解析LLM-as-Judge的评估结果"""
        try:
            start = judgment_text.find('{')
            end = judgment_text.rfind('}') + 1
            if start != -1 and end != 0:
                json_str = judgment_text[start:end]
                judgment_data = json.loads(json_str)
                return judgment_data
            else:
                print("无法解析JSON，尝试手动解析评估结果")
                return {
                    "alignment_score": 0,
                    "is_aligned": False,
                    "reasoning": "无法解析评估结果"
                }
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            return {
                "alignment_score": 0,
                "is_aligned": False,
                "reasoning": "JSON解析失败"
            }
        except Exception as e:
            print(f"解析评估结果时出错: {e}")
            return {
                "alignment_score": 0,
                "is_aligned": False,
                "reasoning": "解析过程出错"
            }

def process_single_qa(qa_pair, knowledge_list, entity, generator):
    """处理单个QA对"""
    try:
        question = qa_pair["question"]
        ground_truth = qa_pair["answer"]
        qa_id = qa_pair["id"]
        
        # 第一步：生成初步推理
        step1_thinking, step1_content, messages = generator.generate_step1_reasoning(question)
        if not step1_content:
            return None
            
        time.sleep(1)  # 避免API限制
        
        # 第二步：基于知识修正答案
        step2_thinking, step2_content = generator.generate_step2_reasoning(question, knowledge_list, step1_content, messages)
        if not step2_content:
            return None
            
        time.sleep(1)
        
        # LLM-as-Judge评估
        judgment_output = generator.judge_reasoning_quality(question, ground_truth, step2_content)
        judgment_data = generator.parse_judgment(judgment_output) if judgment_output else {
            "alignment_score": 0,
            "is_aligned": False,
            "reasoning": "评估失败"
        }
        
        reasoning_action = {
            "entity": entity,
            "qa_id": qa_id,
            "question": question,
            "ground_truth": ground_truth,
            "knowledge_list": knowledge_list,  
            "step1_thinking": step1_thinking,
            "step1_content": step1_content,
            "step2_thinking": step2_thinking,
            "step2_content": step2_content,
            "judgment": judgment_data,
            "accepted": judgment_data.get("is_aligned", False)
        }
        
        return reasoning_action
            
    except Exception as e:
        print(f"处理实体 '{entity}' 的QA对 {qa_pair.get('id', 'unknown')} 时出错: {e}")
        return None

def process_single_entity(entity_data, knowledge_map):
    """处理单个实体 - 实体内部并行处理所有QA对"""
    try:
        entity = entity_data["entity"]
        qa_pairs = entity_data["qa_pairs"]
        
        # 检查知识数据中是否存在该实体
        if entity not in knowledge_map:
            return []
            
        knowledge_list = knowledge_map[entity]["Knowledge"]
        
        # 为每个进程创建独立的生成器
        generator = ReasoningActionGenerator(API_KEY, BASE_URL)
        
        reasoning_actions = []
        
        # 实体内部并行处理所有QA对
        # 由于每个实体最多4个question，我们可以直接并行处理
        with ThreadPoolExecutor(max_workers=min(len(qa_pairs), 4)) as executor:
            # 提交所有QA对处理任务
            future_to_qa = {
                executor.submit(process_single_qa, qa_pair, knowledge_list, entity, generator): qa_pair 
                for qa_pair in qa_pairs
            }
            
            # 收集结果
            for future in as_completed(future_to_qa):
                try:
                    reasoning_action = future.result()
                    if reasoning_action:
                        reasoning_actions.append(reasoning_action)
                except Exception as e:
                    qa_pair = future_to_qa[future]
                    print(f"处理实体 '{entity}' 的QA对 {qa_pair.get('id', 'unknown')} 时出错: {e}")
        
        return reasoning_actions
        
    except Exception as e:
        print(f"处理实体 '{entity_data.get('entity', 'unknown')}' 时出错: {e}")
        return []

def save_batch_results(results, batch_num, total_count, batch_size):
    """每1000条保存一次结果到新文件夹"""
    try:
        # 计算当前批次的起始和结束索引
        start_idx = batch_num * batch_size
        end_idx = start_idx + len(results) - 1
        
        start_idx = int(start_idx)
        end_idx = int(end_idx)

        # 创建新文件夹
        folder_name = f"reasoning_results_{start_idx}_{end_idx}"
        folder_path = os.path.join("/nfsdata/limingye/DeepResearch/Agent/AgentFounder/FAS_data/reasoning_results_10000_39999", folder_name)
        os.makedirs(folder_path, exist_ok=True)
        
        # 保存所有结果
        all_file_path = os.path.join(folder_path, "reasoning_actions_output.json")
        with open(all_file_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 保存接受的结果
        accepted_results = [result for result in results if result["accepted"]]
        accepted_file_path = os.path.join(folder_path, "accepted_reasoning_actions.json")
        with open(accepted_file_path, "w", encoding="utf-8") as f:
            json.dump(accepted_results, f, ensure_ascii=False, indent=2)
        
        print(f"已保存批次 {batch_num}: {len(results)} 条结果到 {folder_name}")
        return True
        
    except Exception as e:
        print(f"保存批次结果时出错: {e}")
        return False

def load_qa_pairs(file_path):
    """加载QA对数据"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"加载QA对数据时出错: {e}")
        return []

def load_knowledge_data(file_path):
    """加载知识数据"""
    try:
        knowledge_data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    knowledge_data.append(json.loads(line.strip()))
        return knowledge_data
    except Exception as e:
        print(f"加载知识数据时出错: {e}")
        return []

def main():
    # 加载数据
    print("加载数据文件...")
    qa_data = load_qa_pairs("qa_pairs_10000_39999.json")
    knowledge_data = load_knowledge_data("reformulated_knowledge_10000_39999.jsonl")
    
    # 创建实体映射以便快速查找
    knowledge_map = {item["Entity"]: item for item in knowledge_data}
    
    # 过滤掉知识数据中不存在的实体
    valid_qa_data = [entity_data for entity_data in qa_data if entity_data["entity"] in knowledge_map]
    
    print(f"总共 {len(valid_qa_data)} 个有效实体需要处理")

    SKIP_FIRST_K = 0
    
    if SKIP_FIRST_K > 0:
        print(f"跳过前 {SKIP_FIRST_K} 个实体")
        valid_qa_data = valid_qa_data[SKIP_FIRST_K:]
        print(f"剩余 {len(valid_qa_data)} 个实体需要处理")
    
    max_processes = 100
    print(f"使用 {max_processes} 个进程并行处理")

    batch_size = 500
    
    # 用于收集所有结果的列表和批次管理
    all_reasoning_actions = []
    current_batch = []
    batch_num = SKIP_FIRST_K * 4 / batch_size
    total_accepted = 0
    total_processed = 0
    
    # 使用进程池并行处理实体
    with ProcessPoolExecutor(max_workers=max_processes) as executor:
        # 提交所有实体处理任务
        future_to_entity = {
            executor.submit(process_single_entity, entity_data, knowledge_map): entity_data 
            for entity_data in valid_qa_data
        }
        
        # 使用tqdm显示进度条
        with tqdm(total=len(valid_qa_data), desc="处理实体") as pbar:
            # 收集结果
            for future in as_completed(future_to_entity):
                entity_data = future_to_entity[future]
                entity_name = entity_data["entity"]
                
                try:
                    reasoning_actions = future.result()
                    
                    # 更新统计
                    entity_accepted = sum(1 for action in reasoning_actions if action["accepted"])
                    total_accepted += entity_accepted
                    total_processed += len(reasoning_actions)
                    
                    # 添加到当前批次和总结果
                    current_batch.extend(reasoning_actions)
                    all_reasoning_actions.extend(reasoning_actions)
                    
                    # 检查是否需要保存批次
                    if len(current_batch) >= batch_size:
                        save_batch_results(current_batch, batch_num, total_processed, batch_size)
                        current_batch = []
                        batch_num += 1
                    
                    # 更新进度条描述
                    pbar.set_description(f"处理实体 '{entity_name}'")
                    pbar.update(1)
                    pbar.set_postfix(
                        accepted=f"{total_accepted}/{total_processed}",
                        rate=f"{total_accepted/max(total_processed,1)*100:.1f}%",
                        batch=f"{batch_num}"
                    )
                        
                except Exception as e:
                    print(f"处理实体 '{entity_name}' 时出现异常: {e}")
                    pbar.update(1)
    
    # 保存最后一批（如果有剩余）
    if current_batch:
        save_batch_results(current_batch, batch_num, total_processed, batch_size)
    
    # 最终统计
    print(f"\n处理完成! 总共处理: {total_processed}, 接受: {total_accepted}, 接受率: {total_accepted/max(total_processed,1)*100:.2f}%")
    print(f"共保存了 {batch_num + 1} 个批次")

if __name__ == "__main__":
    # 在Windows上使用multiprocessing需要这个
    mp.freeze_support()
    main()