import json
import torch
from openai import OpenAI
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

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
        
        # 创建共享的OpenAI客户端，避免每个请求都创建新的连接
        self.client = OpenAI(
            api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',
            base_url='https://yeysai.com/v1'
        )
        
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

            messages = [
                {"role": "system", "content": "You are a professional AI assistant capable of helping users solve a wide range of problems."},
                {"role": "user", "content": prompt}
            ]
            response = self.client.chat.completions.create(
                messages=messages,
                model="gemini-2.5-flash"  
            ).model_dump()
            
            return response['choices'][0]['message']['content'], response['usage']['total_tokens']
            
        except Exception as e:
            print(f"处理实体 {entity} 时出错: {e}")
            return f"Error processing entity {entity}: {str(e)}", 0
    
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
                                     overwrite: bool = True,
                                     max_workers: int = 3):  # 减少并行数避免文件描述符耗尽
        """
        批量处理所有实体的知识重新表述，使用JSONL格式流式输出
        
        Args:
            entity_knowledge_dict: 实体-知识字典
            output_file: 输出JSONL文件路径
            overwrite: 是否覆盖已有文件，默认为True
            max_workers: 并行工作线程数，默认为3避免文件描述符耗尽
        """
        print(f"开始处理 {len(entity_knowledge_dict)} 个实体...")
        print(f"使用 {max_workers} 个并行工作线程")
        
        # 检查输出文件
        if os.path.exists(output_file):
            if overwrite:
                print(f"警告: 输出文件 {output_file} 已存在，将被覆盖")
                os.remove(output_file)
            else:
                print(f"警告: 输出文件 {output_file} 已存在，将追加到文件末尾")
        
        # 准备实体列表
        entity_items = list(entity_knowledge_dict.items())
        
        # 使用线程池并行处理，限制并行数量
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_entity = {}
            for i, (entity, knowledge_list) in enumerate(entity_items):
                future = executor.submit(self._process_single_entity, entity, knowledge_list, i)
                future_to_entity[future] = (entity, i)
            
            # 使用tqdm创建进度条
            with tqdm(total=len(entity_items), desc="处理实体") as pbar:
                total_tokens = 0
                processed_count = 0
                total_knowledge_count = 0
                
                # 打开输出文件（在整个处理过程中保持打开状态）
                with open(output_file, 'w', encoding='utf-8') as f:
                    # 按完成顺序处理结果
                    for future in as_completed(future_to_entity):
                        entity, index = future_to_entity[future]
                        try:
                            raw_output, tokens = future.result()
                            total_tokens += tokens
                            
                            # 解析结果
                            if not raw_output.startswith("Error"):
                                reformulated_knowledge = self.parse_reformulated_knowledge(raw_output)
                            else:
                                reformulated_knowledge = [raw_output]
                            
                            # 写入结果
                            result_obj = {
                                "Entity": entity,
                                "Knowledge": reformulated_knowledge,
                                "processed_index": index
                            }
                            f.write(json.dumps(result_obj, ensure_ascii=False) + '\n')
                            f.flush()
                            
                            processed_count += 1
                            total_knowledge_count += len(reformulated_knowledge)
                            
                            # 更新进度条描述
                            pbar.set_postfix({
                                '当前实体': entity[:20] + '...' if len(entity) > 20 else entity,
                                '知识数': len(reformulated_knowledge),
                                '总token': total_tokens
                            })
                            
                        except Exception as e:
                            print(f"处理实体 {entity} 时出现异常: {e}")
                            # 写入错误结果
                            result_obj = {
                                "Entity": entity,
                                "Knowledge": [f"Error: {str(e)}"],
                                "processed_index": index
                            }
                            f.write(json.dumps(result_obj, ensure_ascii=False) + '\n')
                            f.flush()
                        
                        # 更新进度条
                        pbar.update(1)
                
                print(f"处理完成！结果已保存到: {output_file}")
                print(f"\n统计信息:")
                print(f"总实体数: {processed_count}")
                print(f"总知识数: {total_knowledge_count}")
                if processed_count > 0:
                    print(f"平均每个实体的知识数: {total_knowledge_count/processed_count:.2f}")
                print(f"总消耗token数: {total_tokens}")
                
                return processed_count, total_knowledge_count, total_tokens
    
    def _process_single_entity(self, entity: str, knowledge_list: List[str], index: int):
        """处理单个实体的辅助方法，用于并行处理"""
        return self.reformulate_entity_knowledge(entity, knowledge_list)
    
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
    json_file = "extracted_results_40000_99999.json"
    if not os.path.exists(json_file):
        print(f"错误: 文件 {json_file} 不存在")
        return
    
    entity_knowledge_data = load_entity_knowledge_from_extracted_results(json_file)
    
    if not entity_knowledge_data:
        print("没有找到可处理的数据")
        return
    
    reformulator = SimpleKnowledgeReformulator()
    
    output_file = "reformulated_knowledge_40000_99999.jsonl"

    processed_count, total_knowledge_count, total_tokens = reformulator.batch_reformulate_all_entities(
        entity_knowledge_data, 
        output_file=output_file,
        overwrite=True,
        max_workers=50  
    )

if __name__ == "__main__":
    main()