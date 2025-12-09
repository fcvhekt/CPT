import json
import ast
import torch
import re
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict
import time
import os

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
Please generate a multi-step reasoning problem and its answer based on the given entity and the provided knowledge snippets.

Entity: {entity}
Knowledge snippets: {knowledge_text}

## Requirements:
1. The question must require synthesizing **multiple** knowledge snippets.  
2. It must exercise one of: fact retrieval, numerical calculation, multi-hop reasoning, or synthetic reasoning.
3. Your question must require the solver to follow the solution path step by step, using each relationship in order to arrive at the solution; the clues should be layered so that each step depends on the previous one.  
4. Do not directly mention the actual names, places, dates, or events in the knowledge. Instead, paraphrase or generalize all clues and relationships, so the answer cannot be obtained by simple keyword matching.
5. The question should be concise, logically connected.
6. All time/name/event/place information in the puzzle needs to be obscured.
7. The question must be **challenging**—the agent must perform multiple rounds (>=5) of tool calls to fully resolve the question.  


**MOST Important**: Before generating questions, consider how many tool calls an agent AI would need to solve the problem. You should design complex problems that require at least five tool calls to resolve.

## How to think:
1.Clarify which one of the four types - fact retrieval, numerical calculation, multi-hop reasoning, or synthetic reasoning - you intend to choose for question synthesis, and output in the final specified format.
2.Browse all knowledge sources, firstly pretend you are an Agent AI and consider how many tool calls you will need for this question, then based on the above generation requirements, clearly define the questions and answers you want to generate.
3.Record your thought process. For example, if it's a numerical calculation type question, clearly explain how the calculation is performed and which pieces of knowledge are involved; if it's a multi-hop reasoning type question, clearly explain the reasoning logic, which pieces of knowledge are used for reasoning, and the sequence in which the knowledge is applied. Output this thought process in the final specified format.

## Example (for illustration only):
Source Entity: Paris  
Knowledge 1: The Louvre welcomed 8.7 million visitors in 2024. Visitor numbers thus remained at 2023 levels (8.9 million visitors) in the rather unique context of the Paris 2024 Olympic and Paralympic Games.  
Knowledge 2: In 2023, France's bedbug outbreak sparked a political row; Paris pushed pre-2024 Olympic action, and the transport minister summoned transit operators.  
Knowledge 3: At Paris 2025, Airbus announced 132 firm orders and up to 106 additional options—increases from AviLease (40+37), Riyadh Air (25+25), ANA (27), LOT (40+44)—underscoring Paris as a global aviation deal hub.  
Generated QA pairs:
Question: At the biennial aerospace marketplace named after the city whose pyramid-fronted museum recorded high single-digit millions of visitors during a period of global athletic celebration, and where the year before a citywide nuisance led authorities to convene transit operators, which buyer placed a perfectly balanced commitment with firm orders equal to options?  
Answer: Riyadh Air  



## Output Format:
<thinking>
**Chain of Thought**
</thinking>
<generation>
{{
  "question": "generated question",
  "answer": "reference answer",
  "question type": "one of [fact retrieval, numerical calculation, multi-hop reasoning, synthetic reasoning]"
  "reasoning": "full reasoning chain from snippets to answer",
  "hops": how many tool calls for an Agent AI to solve the question
}}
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
            knowledge_text=knowledge_text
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
            model="gemini-2.5-pro" 
        ).model_dump()

        response = response_raw['choices'][0]['message']['content']
        tokens = response_raw['usage']['total_tokens']
        print(response)
        start_idx = response.find("<generation>") + 12
        end_idx = response.rfind("</generation>")

        end_time = time.time()
        if start_idx != -1 and end_idx != -1:
            json_str = response[start_idx:end_idx]
            #print(json_str)
            try:
                backup = json_str
                try:
                    json_str = json.dumps(json_str, ensure_ascii=False)
                    json_str = ast.literal_eval(json_str)
                except:
                    json_str = backup
                qa_pair = json.loads(json_str)
                print(f"本次耗时{end_time - start_time}s")
                return qa_pair, tokens, end_time - start_time
            
            except:
                print(f"警告: 输出不符合json格式")
                return {
                    "question": f"No valid JSON found for {entity}",
                    "answer": "N/A",
                    "question type": "unknown",
                    "reasoning": f"Response: {response}",
                },tokens, 0, end_time - start_time
            
        else:
            print(f"警告: 未找到有效的JSON响应")
            return {
                "question": f"No valid JSON found for {entity}",
                "answer": "N/A",
                "question type": "unknown",
                "reasoning": f"Response: {response}",
            },tokens, end_time - start_time
                    
            
    
    def batch_generate_qa_pairs(self, input_file: str = "reformulated_knowledge.jsonl", 
                               output_file: str = "qa_pairs.json"):
        """
        批量为所有实体生成QA对
        
        Args:
            input_file: 输入JSONL文件路径
            output_file: 输出JSON文件路径
        """
        entities_data = self.load_jsonl_file(input_file)
        
        if not entities_data:
            print("没有找到可处理的数据")
            return
        
        print(f"开始为 {len(entities_data)} 个实体生成QA对...")
        
        results = []
        total_tokens = 0
        total_time = 0
        num = 0
        
        for i, entity_data in enumerate(entities_data):
            entity = entity_data["Entity"]
            knowledge_list = entity_data["Knowledge"]
            
            print(f"处理实体 {i+1}/{len(entities_data)}: {entity} (包含 {len(knowledge_list)} 条知识)")
            
            if len(knowledge_list) < 2:
                print(f"  跳过实体 {entity}: 知识数量不足")
                continue
            
            #breakpoint()
            qa_pair, tokens, time = self.generate_qa_pair(entity, knowledge_list)
            total_tokens += tokens
            total_time += time
            result = {
                "entity": entity,
                "knowledge_count": len(knowledge_list),
                "token_num":tokens, 
                "qa_pair": qa_pair
            }
            
            results.append(result)
            num += 1
            print(f"  实体 {entity} 生成QA对完成")
            
            # 清空GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"QA对生成完成！结果已保存到: {output_file}")
        print(f"总共消耗 {total_tokens} tokens")
        print(f"总共耗时{total_time}s")
        avg_time = total_time / num
        print(f"平均耗时{avg_time}s")
        
        self.print_qa_statistics(results)
        
        return results
    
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
            qa_pair = result["qa_pair"]
            
            # 检查是否为有效QA对（非错误响应）
            if (qa_pair.get("question") and 
                not qa_pair["question"].startswith("Error") and 
                not qa_pair["question"].startswith("Incomplete") and
                not qa_pair["question"].startswith("No valid")):
                valid_qa_pairs += 1
                
                # 统计问题类型
                question_type = qa_pair.get("question type", "unknown")
                if question_type in question_type_count:
                    question_type_count[question_type] += 1
                else:
                    question_type_count["unknown"] += 1
                
                # 统计推理链长度
                reasoning = qa_pair.get("reasoning", "")
                reasoning_lengths.append(len(reasoning))
        
        # 计算平均推理链长度
        avg_reasoning_length = sum(reasoning_lengths) / len(reasoning_lengths) if reasoning_lengths else 0
        
        print(f"\nQA对生成统计信息:")
        print(f"总处理实体数: {total_entities}")
        print(f"有效QA对数量: {valid_qa_pairs}")
        print(f"有效生成率: {(valid_qa_pairs/total_entities)*100:.1f}%")
        print(f"问题类型分布:")
        for qtype, count in question_type_count.items():
            if count > 0:
                percentage = (count / valid_qa_pairs) * 100 if valid_qa_pairs > 0 else 0
                print(f"  {qtype}: {count} ({percentage:.1f}%)")
        #print(f"平均推理链长度: {avg_reasoning_length:.0f} 字符")
        

def main():

    input_file = "reformulated_knowledge.jsonl"
    if not os.path.exists(input_file):
        print(f"错误: 文件 {input_file} 不存在")
        print("请先运行知识重新表述代码生成 reformulated_knowledge.jsonl 文件")
        return
    
    qa_generator = QAPairGenerator()
    
    output_file = "qa_pairs.json"
    results = qa_generator.batch_generate_qa_pairs(
        input_file=input_file,
        output_file=output_file
    )
    

if __name__ == "__main__":
    main()