import json
import torch
from openai import OpenAI
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List
import os

class SimpleKnowledgeReformulator:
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
        
        self.prompt_template = """# Knowledge Reformulation Task for Entity-Knowledge Mapping

## Task Objective
You are an expert knowledge engineer tasked with reformulating raw text into condensed, high-density knowledge statements for building entity-knowledge mappings. Your goal is to analyze a collection of related knowledge about an entity and reorganize it into precise, retrievable knowledge statements.

## Core Reformulation Principles (STRICTLY FOLLOW)

## Most Important and Must be strictly adhered to !!!: 
For all lists or inventories in the original text—such as an author's all works, every letter of an alphabet, all brands of a product, etc.—do not give sweeping summaries. While compressing the material into a single knowledge statement, include every item that is explicitly listed. We require high knowledge-density and information-density, but no information or knowledge should be omitted.

## 1. Information Density
Compress text into concise, information-rich statements by merging related information and prioritizing content richness over brevity.

## 2. Time Preservation  
Retain all time markers, chronological order, and temporal relationships while maintaining temporal context.

## 3. Context Integrity
Keep original context and background, maintain domain terminology and style, and preserve logical connections.

## 4. Retrieval Optimization
Structure information for easy matching and complex question generation while supporting multi-step reasoning.

## 5. Specificity Focus
Avoid Wikipedia-style generalizations, preserve specific nouns and numerical data, and focus on actionable, detailed knowledge.

## Detailed Examples from Original Research

### Example: Basic Reformulation

**Original Text:**
"The number of tourist arrivals in France increased from 3,793 thousand in May 2025 to 4,222 thousand in June"

**Reformulated Knowledge:**
"Tourist arrivals in France reached 4,222 thousand in June 2025"

## Output Format Requirements

Analyze the provided knowledge collection about an entity and reorganize it into logically grouped, high-density knowledge statements. 

MUST Output in the following format:

knowledge1: [reformulated statement 1]
knowledge2: [reformulated statement 2]
knowledge3: [reformulated statement 3]
...

You should determine the optimal number of knowledge statements and how to group related information. Each knowledge statement should be:
- few sentences
- Highly informative and self-contained
- Logically organized and grouped with related information

## Input Knowledge Collection

Here is the raw knowledge collection about the entity:

{knowledge_text}

Please analyze this knowledge collection and output the reformulated knowledge statements in the specified format:"""
    
    def reformulate_entity_knowledge(self, entity: str, knowledge_list: List[str]) -> str:
        """
        为单个实体的所有知识进行重新表述
        """
        try:
            # 将所有知识合并为一段文本
            knowledge_text = "\n".join(knowledge_list)
            
            prompt = self.prompt_template.format(knowledge_text=knowledge_text)

            client = OpenAI(
                api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',  # 替换为您的令牌
                base_url='https://yeysai.com/v1'
            )
            
            messages = [
                {"role": "system", "content": "You are a professional AI assistant capable of helping users solve a wide range of problems."},
                {"role": "user", "content": prompt}
            ]
            response = client.chat.completions.create(
                messages=messages,
                model="gemini-2.5-pro"  
            ).model_dump()
            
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
            
            return response['choices'][0]['message']['content'], response['usage']['total_tokens']
            #return response
            
        except Exception as e:
            print(f"处理实体 {entity} 时出错: {e}")
            return f"Error processing entity {entity}: {str(e)}"
    
    def parse_reformulated_knowledge(self, raw_output: str) -> List[str]:
        """
        解析模型输出，提取重新表述的知识列表
        """
        knowledge_list = []
        
        lines = raw_output.strip().split('\n')
        
        for line in lines:
            line = line.strip()
            
            if re.match(r'knowledge\d+:', line, re.IGNORECASE):
                # 提取冒号后的内容
                parts = line.split(':', 1)
                if len(parts) == 2:
                    knowledge_text = parts[1].strip()
                    if knowledge_text:  # 确保不是空字符串
                        knowledge_list.append(knowledge_text)
        
        return knowledge_list
    
    def batch_reformulate_all_entities(self, entity_knowledge_dict: Dict[str, List[str]], 
                                     output_file: str = "reformulated_knowledge.jsonl",
                                     overwrite: bool = True):
        """
        批量处理所有实体的知识重新表述，使用JSONL格式流式输出
        
        Args:
            entity_knowledge_dict: 实体-知识字典
            output_file: 输出JSONL文件路径
            overwrite: 是否覆盖已有文件，默认为True
        """
        print(f"开始处理 {len(entity_knowledge_dict)} 个实体...")
        

        processed_count = 0
        total_knowledge_count = 0
        

        progress_file = output_file.replace('.jsonl', '_progress.txt')
        

        if os.path.exists(output_file):
            if overwrite:
                print(f"警告: 输出文件 {output_file} 已存在，将被覆盖")

                os.remove(output_file)
            else:
                print(f"警告: 输出文件 {output_file} 已存在，将追加到文件末尾")
        

        start_index = 0
        if os.path.exists(progress_file):
            if overwrite:
                print(f"删除进度文件: {progress_file}")
                os.remove(progress_file)
            else:
                try:
                    with open(progress_file, 'r', encoding='utf-8') as f:
                        start_index = int(f.read().strip())
                    print(f"检测到进度文件，从第 {start_index} 个实体继续处理")
                except:
                    print("进度文件损坏，从头开始处理")
        

        entity_items = list(entity_knowledge_dict.items())
        
        total_tokens = 0

        with open(output_file, 'a' if start_index > 0 and not overwrite else 'w', encoding='utf-8') as f:
            for i, (entity, knowledge_list) in enumerate(entity_items[start_index:], start=start_index):
                print(f"处理实体 {i+1}/{len(entity_items)}: {entity} ")

                raw_output, tokens= self.reformulate_entity_knowledge(entity, knowledge_list)
                total_tokens += tokens

                reformulated_knowledge = self.parse_reformulated_knowledge(raw_output)
                
                result_obj = {
                    "Entity": entity,
                    "Knowledge": reformulated_knowledge,
                    "processed_index": i
                }
                
                f.write(json.dumps(result_obj, ensure_ascii=False) + '\n')
                f.flush()  
                
                processed_count += 1
                total_knowledge_count += len(reformulated_knowledge)
                
                print(f"  实体 {entity} 生成 {len(reformulated_knowledge)} 条重新表述的知识")
                
                with open(progress_file, 'w', encoding='utf-8') as pf:
                    pf.write(str(i + 1))
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        if os.path.exists(progress_file):
            os.remove(progress_file)
        
        print(f"处理完成！结果已保存到: {output_file}")
        
        print(f"\n统计信息:")
        print(f"总实体数: {processed_count}")
        print(f"总知识数: {total_knowledge_count}")
        if processed_count > 0:
            print(f"平均每个实体的知识数: {total_knowledge_count/processed_count:.2f}")
        
        print(f"总消耗token数: {total_tokens}")
        
        return processed_count, total_knowledge_count, total_tokens
    
    def load_jsonl_results(self, jsonl_file: str) -> List[Dict]:
        """
        从JSONL文件加载结果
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

def load_entity_knowledge_from_extracted_results(json_file: str) -> Dict[str, List[str]]:
    """
    从extracted_results.json文件加载实体知识数据
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        entity_knowledge_dict = {}
        
        if isinstance(data, list):
            for item in data:
                if 'entity' in item and 'knowledge' in item:
                    entity = item['entity']
                    knowledge_list = item['knowledge']
                    entity_knowledge_dict[entity] = knowledge_list
        
        elif isinstance(data, dict):
            for entity, knowledge_list in data.items():
                if isinstance(knowledge_list, list):
                    entity_knowledge_dict[entity] = knowledge_list
        
        print(f"成功加载 {len(entity_knowledge_dict)} 个实体")
        return entity_knowledge_dict
        
    except Exception as e:
        print(f"加载JSON文件失败: {e}")
        return {}

def main():

    json_file = "extracted_results.json"
    if not os.path.exists(json_file):
        print(f"错误: 文件 {json_file} 不存在")
        return
    
    entity_knowledge_data = load_entity_knowledge_from_extracted_results(json_file)
    
    if not entity_knowledge_data:
        print("没有找到可处理的数据")
        return
    
    reformulator = SimpleKnowledgeReformulator()
    
    output_file = "reformulated_knowledge.jsonl"

    processed_count, total_knowledge_count, total_tokens = reformulator.batch_reformulate_all_entities(
        entity_knowledge_data, 
        output_file=output_file,
        overwrite=True  
    )
    
    #results = reformulator.load_jsonl_results(output_file)
    #print(f"从JSONL文件成功加载了 {len(results)} 个实体的数据")

if __name__ == "__main__":
    main()