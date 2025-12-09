import json
import ast
import torch
import re
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict
import time
import os
import multiprocessing as mp
from tqdm import tqdm

class QAPairGenerator:
    def __init__(self):
        """def __init__(self, model_name="/nfsdata/limingye/model/Qwen2.5-7B-Instruct"):
        self.model_name = model_name
        
        print(f"Loading model: {model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)"""
        
        self.qa_prompt_template = """\
You are an expert question-crafter who specializes in creating complex questions (and their answers) to train an agent's reasoning and tool-use abilities.  
Please generate {k} multi-step reasoning problems and there answers based on the given entity and the provided knowledge snippets.

Entity: {entity}
Knowledge snippets: {knowledge_text}

## Requirements:
1. Each question must require synthesizing **multiple** knowledge snippets.  
2. Each question must exercise **at least** one of these four styles: fact retrieval, numerical calculation, multi-hop reasoning, or synthetic reasoning.
3, You should generate {k} questions and their style must be different.
4. Each question must require the solver to follow the solution path step by step, using each relationship in order to arrive at the solution; the clues should be layered so that each step depends on the previous one.  
5. Do not directly mention the actual names, places, dates, or events in the knowledge. Instead, paraphrase or generalize all clues and relationships, so the answer cannot be obtained by simple keyword matching.
6. Each question should be concise, logically connected.
7. All time/name/event/place information in the puzzle needs to be obscured.
8. Each question must be **challenging**—the agent must perform multiple rounds (>=5) of tool calls to fully resolve the question.  


**MOST Important**: Before generating questions, consider how many tool calls an agent AI would need to solve the problem. You should design complex problems that require at least five tool calls to resolve.

## How to think:
1.For each question,clarify which of these four types - fact retrieval, numerical calculation, multi-hop reasoning, or synthetic reasoning - you intend to choose for question synthesis, and output in the final specified format. Notice that you may select more than one type, and the type(s) chosen for this question must not be identical to those used in any previous question.
2.For each question,Browse all knowledge sources, firstly pretend you are an Agent AI and consider how many tool calls you will need for this question, then based on the above generation requirements, clearly define the questions and answers you want to generate.Notice that the question must need multi tool calls to solve.
3.For each question,Record your thought process. For example, if it's a numerical calculation type question, clearly explain how the calculation is performed and which pieces of knowledge are involved; if it's a multi-hop reasoning type question, clearly explain the reasoning logic, which pieces of knowledge are used for reasoning, and the sequence in which the knowledge is applied. Output this thought process in the final specified format.


## Output Format:
<thinking>
**Chain of Thought**
</thinking>
<generation>
[
{{
  "id": 1,
  "question": "generated question",
  "answer": "reference answer",
  "question type": "one or more from [fact retrieval, numerical calculation, multi-hop reasoning, synthetic reasoning]"
  "reasoning": "full reasoning chain from snippets to answer",
  "hops": how many tool calls for an Agent AI to solve the question
}}
...
...
{{
  "id": {k},
  "question": "generated question",
  "answer": "reference answer",
  "question type": "one or more from [fact retrieval, numerical calculation, multi-hop reasoning, synthetic reasoning]"
  "reasoning": "full reasoning chain from snippets to answer",
  "hops": how many tool calls for an Agent AI to solve the question
}}
]
</generation>

The output must have these Identifier:<thinking>, </thinking>, <generation>, </generation>. Between <thinking> and </thinking>, you can output your chain of thought.This part is to help you think and solve my mission for you. Between <generation> and </generation>, you can only generate the specific JSON format.
"""

    
    def format_knowledge_snippets(self, knowledge_list: List[str]) -> str:
        """将知识列表格式化为带索引的文本"""
        formatted = ""
        for i, knowledge in enumerate(knowledge_list):
            formatted += f"Knowledge {i}: {knowledge}\n"
        return formatted.strip()
    
    def generate_qa_pair(self, entity: str, knowledge_list: List[str]) -> Dict:
        """
        为单个实体生成QA对
        
        Args:
            entity: 实体名称
            knowledge_list: 该实体对应的知识列表
            
        Returns:
            QA对字典
        """
        start_time = time.time()

        knowledge_text = self.format_knowledge_snippets(knowledge_list)
        
        prompt = self.qa_prompt_template.format(
            entity=entity,
            knowledge_text=knowledge_text,
            k = 4   #每个entity生成多少个问题
        )
        
        client = OpenAI(
            api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',  # 替换为您的令牌
            base_url='https://yeysai.com/v1'
        )

        messages = [
            {"role": "system", "content": "You are a professional AI assistant capable of helping users solve a wide range of problems."},
            {"role": "user", "content": prompt}
        ]
        
        """text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=10000,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]"""

        response_raw = client.chat.completions.create(
            messages=messages,
            model="gemini-2.5-flash" 
        ).model_dump()

        response = response_raw['choices'][0]['message']['content']
        tokens = response_raw['usage']['total_tokens']
        #print(response)
        start_idx = response.find("<generation>") + 13
        end_idx = response.rfind("</generation>") -1

        end_time = time.time()
        if start_idx != -1 and end_idx != -1:
            json_str = response[start_idx:end_idx]
            #print(json_str)
            try:
                backup = json_str
                try:
                    #做转义
                    json_str = json.dumps(json_str, ensure_ascii=False)
                    json_str = ast.literal_eval(json_str)
                except:
                    json_str = backup
                #print(type(json_str),"\n",json_str)
                chunks = re.findall(r'\{[^{}]*\}', json_str)
                qa_pairs = []
                if not chunks:
                    print ("chunks fail")
                    raise ValueError("Missing required fields")
                #else:
                #    print(chunks)
                for chunk in chunks:
                    try:
                        qa_pair = json.loads(chunk)
                        qa_pairs.append(qa_pair)
                    except json.JSONDecodeError:
                        continue
                
                qa_pairs = [json.loads(c) for c in chunks]  # 返回一个list
                print(f"本次耗时{end_time - start_time}s")
                return qa_pairs, tokens, end_time - start_time
            
            except:
                print(f"警告: 输出不符合json格式")
                return [{
                    "question": f"No valid JSON found for {entity}",
                    "answer": "N/A",
                    "question type": "unknown",
                    "reasoning": f"Response: {response}",
                    "hops": 0,
                }],tokens, 0, end_time - start_time
            
        else:
            print(f"警告: 未找到有效的JSON响应")
            return [{
                "question": f"No valid JSON found for {entity}",
                "answer": "N/A",
                "question type": "unknown",
                "reasoning": f"Response: {response}",
                "hops": 0,
            }],tokens, end_time - start_time
    
    def _process_single_entity_wrapper(self, args):
        """
        包装函数，用于并行处理单个实体
        """
        entity_data, idx, total = args
        entity = entity_data["Entity"]
        knowledge_list = entity_data["Knowledge"]
        
        print(f"处理实体 {idx+1}/{total}: {entity} (包含 {len(knowledge_list)} 条知识)")
        
        if len(knowledge_list) < 2:
            print(f"  跳过实体 {entity}: 知识数量不足")
            return None
        
        try:
            qa_pairs, tokens, processing_time = self.generate_qa_pair(entity, knowledge_list)
            #if entity == "Actrius":
            #    print (qa_pairs)
            result = {
                "entity": entity,
                "knowledge_count": len(knowledge_list),
                "token_num": tokens,
                "qa_pairs": qa_pairs
            }
            print(f"  实体 {entity} 生成QA对完成")
            return result, tokens, processing_time
        except Exception as e:
            print(f"  处理实体 {entity} 时出错: {e}")
            return None
    
    def batch_generate_qa_pairs(self, input_file: str = "reformulated_knowledge.jsonl", 
                               output_file: str = "qa_pairs.json",
                               num_workers: int = None):
        """
        批量为所有实体生成QA对（并行版本）
        
        Args:
            input_file: 输入JSONL文件路径
            output_file: 输出JSON文件路径
            num_workers: 并行工作进程数，默认为CPU核心数
        """
        entities_data = self.load_jsonl_file(input_file)
        
        if not entities_data:
            print("没有找到可处理的数据")
            return
        
        # 过滤掉知识数量不足的实体
        filtered_entities = [data for data in entities_data if len(data["Knowledge"]) >= 2]
        print(f"开始为 {len(filtered_entities)} 个实体生成QA对...")
        
        if num_workers is None:
            num_workers = min(mp.cpu_count(), len(filtered_entities))
        
        print(f"使用 {num_workers} 个并行工作进程")
        
        task_args = [
            (entity_data, i, len(filtered_entities)) 
            for i, entity_data in enumerate(filtered_entities)
        ]
        
        results = []
        total_tokens = 0
        total_time = 0
        successful_count = 0
        
        # 先写入空数组开始
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False)
        
        # 使用进程池并行处理
        with mp.Pool(processes=num_workers) as pool:
            for result_data in tqdm(
                pool.imap(self._process_single_entity_wrapper, task_args),
                total=len(filtered_entities),
                desc="生成QA对"
            ):
                if result_data is not None:
                    result, tokens, processing_time = result_data
                    results.append(result)
                    total_tokens += tokens
                    total_time += processing_time
                    successful_count += 1
                    
                    # 实时写入：追加当前结果到文件
                    self._append_to_json_file(output_file, result)
        
        print(f"QA对生成完成！结果已保存到: {output_file}")
        print(f"成功处理 {successful_count}/{len(filtered_entities)} 个实体")
        print(f"总共消耗 {total_tokens} tokens")
        #print(f"总共耗时 {total_time:.2f}s")
        
        if successful_count > 0:
            avg_time = total_time / successful_count
            print(f"平均耗时 {avg_time:.2f}s")
        
        self.print_qa_statistics(results)
        
        return results
    
    def _append_to_json_file(self, filename: str, data: Dict):
        """
        将单个实体的结果追加到JSON文件中
        """
        try:
            # 读取现有数据
            if os.path.exists(filename) and os.path.getsize(filename) > 0:
                with open(filename, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
            else:
                existing_data = []
            
            # 追加新数据
            existing_data.append(data)
            
            # 写入更新后的数据
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"写入文件 {filename} 时出错: {e}")
    
    def load_jsonl_file(self, jsonl_file: str) -> List[Dict]:
        """
        从JSONL文件加载数据
        """
        results = []
        try:
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        results.append(json.loads(line))
            print(f"从 {jsonl_file} 加载了 {len(results)} 条记录")
        except Exception as e:
            print(f"加载JSONL文件失败: {e}")
        return results
    
    def print_qa_statistics(self, results: List[Dict]):
        """
        打印QA对生成统计信息
        """
        total_entities = len(results)
        question_type_count = {
            "fact retrieval": 0,
            "numerical calculation": 0, 
            "multi-hop reasoning": 0,
            "synthetic reasoning": 0,
            "unknown": 0
        }
        
        valid_qa_pairs = 0
        reasoning_lengths = []
        
        for result in results:
            qa_pairs = result["qa_pairs"]
            
            # 检查是否为有效QA对（非错误响应）
            for qa_pair in qa_pairs:
                if (qa_pair.get("question") and 
                    not qa_pair["question"].startswith("Error") and 
                    not qa_pair["question"].startswith("Incomplete") and
                    not qa_pair["question"].startswith("No valid")):
                    valid_qa_pairs += 1
                
                # 统计问题类型
                #question_type = qa_pair.get("question type", "unknown")
                #if question_type in question_type_count:
                #    question_type_count[question_type] += 1
                #else:
                #    question_type_count["unknown"] += 1
                
                # 统计推理链长度
                reasoning = qa_pair.get("reasoning", "")
                reasoning_lengths.append(len(reasoning))
        
        # 计算平均推理链长度
        avg_reasoning_length = sum(reasoning_lengths) / len(reasoning_lengths) if reasoning_lengths else 0
        
        print(f"\nQA对生成统计信息:")
        print(f"总处理实体数: {total_entities}")
        print(f"有效QA对数量: {valid_qa_pairs}")
        #print(f"有效生成率: {(valid_qa_pairs/total_entities)*100:.1f}%")
        """print(f"问题类型分布:")
        for qtype, count in question_type_count.items():
            if count > 0:
                percentage = (count / valid_qa_pairs) * 100 if valid_qa_pairs > 0 else 0
                print(f"  {qtype}: {count} ({percentage:.1f}%)")"""
        #print(f"平均推理链长度: {avg_reasoning_length:.0f} 字符")
        

def main():
    input_file = "reformulated_knowledge_10000_39999.jsonl"
    if not os.path.exists(input_file):
        print(f"错误: 文件 {input_file} 不存在")
        print("请先运行知识重新表述代码生成 reformulated_knowledge.jsonl 文件")
        return
    
    qa_generator = QAPairGenerator()
    
    output_file = "qa_pairs_10000_39999.json"
    
    results = qa_generator.batch_generate_qa_pairs(
        input_file=input_file,
        output_file=output_file,
        num_workers=30   # 指定工作进程数
    )
    

if __name__ == "__main__":
    # 在Windows上使用多进程时需要这个保护
    main()