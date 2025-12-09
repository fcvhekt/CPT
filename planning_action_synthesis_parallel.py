import json
import time
import re
import os
from typing import List, Dict, Any, Tuple
from openai import OpenAI
import concurrent.futures
from tqdm import tqdm

class PlanningActionGenerator:
    def __init__(self):
        # 初始化API客户端
        self.client = OpenAI(
            api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',
            base_url='https://yeysai.com/v1'
        )
        
        
        # LLM-as-Judge评估提示词
        self.judge_prompt_template = """\
Act as an expert AI planning evaluator. Assess the quality of this first-step planning trajectory.

QUESTION: {question}
Trajectory: {content}

EVALUATION CRITERIA:
1. RELEVANCE - Does the analysis directly address the core requirements of the question?
2. COMPLETENESS - Does the analysis identify key information needs and potential challenges?
3. FEASIBILITY - Is the first action specific, actionable, and likely to produce useful results?
4. LOGICAL FLOW - Is there a clear connection between the analysis and the proposed action?
5. KNOWLEDGE ALIGNMENT - Does the action have high probability of acquiring the necessary knowledge to solve the problem?

SCORING GUIDELINES:
- ACCEPT: Analysis is insightful, action is well-targeted and feasible
- REJECT: Analysis misses key points, action is vague or unlikely to succeed

OUTPUT FORMAT:
<verdict>
ACCEPT or REJECT
</verdict>
<score>
1-10 (optional quality score)
</score>
<reasoning>
[Comprehensive evaluation explaining the verdict]
</reasoning>
<improvement_suggestions>
[Specific suggestions for improvement if rejected]
</improvement_suggestions>
"""

    def extract_questions(self, input_file: str) -> List[Dict]:
        """
        从新的文件格式中提取所有问题
        """
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            questions = []
            for entity_data in data:
                entity = entity_data.get('entity', '')
                qa_pairs = entity_data.get('qa_pairs', [])
                
                for qa_pair in qa_pairs:
                    question = qa_pair.get('question', '')
                    if question and not question.startswith(('Error', 'No valid', 'JSON解析失败')):
                        questions.append({
                            'question': question,
                            'entity': entity,
                            'original_data': qa_pair
                        })
            
            print(f"成功提取 {len(questions)} 个有效问题")
            return questions
            
        except Exception as e:
            print(f"提取问题失败: {e}")
            return []

    def generate_planning_action_with_retry(self, question: str, max_retries: int = 3, base_delay: float = 2.0) -> Dict[str, Any]:
        """
        生成规划动作，带重试机制
        """
        
        messages = [
            {
                "role": "system",
                "content": """\
# General Objective

You are given a task; break it down into clear steps and simulate a first-step trajectory that includes both the initial analysis and the first tool call.

## Task Strategy

1. **Analyze the user's request** to clarify the task objective, break it down into clear sub-goals, and arrange them in logical order.
2. **If the task does not require tool use, think step by step and answer the user directly.**
3. **If the task requires tool use, develop a concise step-by-step plan** (e.g., 1., 2., 3.), with each step corresponding to a specific sub-goal, obey tool-use guidelines to solve the task.
4. For the sub-goals can be answered parrallelly, you can call search tool with multiple queries in one step to solve them at the same time.
5. Do not generate the whole chain of reasoning and the final answer. Generate a single simulated first-step trajectory only.

Please generate:
1. Initial problem analysis (problem decomposition, information requirements identification)
2. First-step action prediction (specific tool invocation or reasoning step)

**Important**: You should not actually call the tool; you just need to return the thought process before the first tool call and the tool along with its parameters that need to be called in the first step. You can not return the result after the first tool call or any subsequent content.

Requirements:
- Analysis should be in-depth, identifying the core challenges and required information.
- First action should be specific and explicit, indicating the tool to use and its parameters.
- Do not generate complete solutions, only the first step of reasoning and tool call.

## Tool-Use Guidelines
1. **Call only one tool per step**, prioritizing the tool that best advances the current sub-goal.
2. **After the first tool call, stop responding immediately** and finish the whole reasoning.Do not assume results or continue analysis.
3. **Do not wait for the tool results**.Immediately terminate reasoning after giving the tool call.
4.**For the search tool**: You can give queries to the search tool, you can search one goal with multiple different queries at the same time, and you can also search for different goals with different queries at the same time.


**Your goal: Generate a first-step trajectory, minimize any unnecessary thinking, provide a detailed problem analysis and decomposition, specify the action (tool call) required for the first step, and then immediately terminate all thought and generation. **

# Tools

You can call one(first step) function to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "search", "description": "Perform Google web searches then returns a string of the top search results. Accepts multiple queries.", "parameters": {"type": "object", "properties": {"query": {"type": "array", "items": {"type": "string", "description": "The search query."}, "minItems": 1, "description": "The list of search queries."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visit", "description": "Visit webpage(s) and return the summary of the content.", "parameters": {"type": "object", "properties": {"url": {"type": "array", "items": {"type": "string"}, "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs."}, "goal": {"type": "string", "description": "The specific information goal for visiting webpage(s)."}}, "required": ["url", "goal"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

"""
            },
            {
                "role": "user",
                "content": question
            }
        ]
        
        for attempt in range(max_retries):
            try:
                start_time = time.time()
                
                response = self.client.chat.completions.create(
                    messages=messages,
                    model="deepseek-v3.2-exp-thinking",
                    temperature=1
                ).model_dump()
                
                end_time = time.time()
                processing_time = end_time - start_time
                
                content = response['choices'][0]['message']['content']
                thinking = response['choices'][0]['message'].get("reasoning_content", "")
                tokens = response['usage']['total_tokens']
                
                #with open("/nfsdata/limingye/DeepResearch/Agent/AgentFounder/FAS_data/planning_results/message.json", 'a', encoding='utf-8') as f:
                #    json.dump(response['choices'][0]['message'], f, indent=2, ensure_ascii=False)
                
                return {
                    "success": True,
                    "content": content,
                    "thinking": thinking,
                    "tokens_used": tokens,
                    "processing_time": processing_time
                }
                
            except Exception as e:
                print(f"生成规划动作失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    # 指数退避等待
                    delay = base_delay * (2 ** attempt)
                    print(f"等待 {delay} 秒后重试...")
                    time.sleep(delay)
                else:
                    return {
                        "success": False,
                        "error": str(e)
                    }

    def judge_planning_action_with_retry(self, question: str, planning_action: Dict, max_retries: int = 3, base_delay: float = 2.0) -> Dict[str, Any]:
        """
        进行LLM-as-Judge评估，带重试机制
        """
        prompt = self.judge_prompt_template.format(
            question=question,
            content=planning_action.get('content', '')
        )
        
        messages = [
            {
                "role": "system", 
                "content": "You are a professional AI assistant, ready to help users solve all kinds of problems."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        for attempt in range(max_retries):
            try:
                start_time = time.time()
                
                response = self.client.chat.completions.create(
                    messages=messages,
                    model="gpt-4o",
                    temperature=0
                ).model_dump()
                
                end_time = time.time()
                processing_time = end_time - start_time
                
                content = response['choices'][0]['message']['content']
                tokens = response['usage']['total_tokens']
                
                # 解析评估结果
                verdict = self._extract_between_tags(content, "verdict")
                score = self._extract_between_tags(content, "score")
                reasoning = self._extract_between_tags(content, "reasoning")
                improvement = self._extract_between_tags(content, "improvement")
                
                return {
                    "success": True,
                    "verdict": verdict.strip().upper() if verdict else "UNKNOWN",
                    "score": score,
                    "reasoning": reasoning,
                    "improvement": improvement,
                    "tokens_used": tokens,
                    "processing_time": processing_time
                }
                
            except Exception as e:
                print(f"评估规划动作失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    # 指数退避等待
                    delay = base_delay * (2 ** attempt)
                    print(f"等待 {delay} 秒后重试...")
                    time.sleep(delay)
                else:
                    return {
                        "success": False,
                        "error": str(e),
                        "verdict": "UNKNOWN"
                    }

    def _extract_between_tags(self, text: str, tag: str) -> str:
        """从标签中提取内容"""
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start_idx = text.find(start_tag)
        end_idx = text.find(end_tag)
        
        if start_idx != -1 and end_idx != -1:
            return text[start_idx + len(start_tag):end_idx].strip()
        return ""

    def process_all_questions_parallel(self, input_file: str, output_dir: str, max_questions: int = None, 
                                     max_workers: int = 10, skip_questions: int = 0, batch_size: int = 1000,
                                     max_retries: int = 3, retry_delay: float = 2.0):
        """
        并行处理所有问题：生成规划动作并进行评估，输出拆分文件
        每处理batch_size条结果保存一次
        添加重试机制处理API调用失败
        """
        # 提取问题
        questions = self.extract_questions(input_file)
        
        if not questions:
            print("没有找到可处理的问题")
            return
        
        # 跳过前skip_questions个问题
        if skip_questions > 0:
            if skip_questions >= len(questions):
                print(f"跳过问题数 {skip_questions} 超过总问题数 {len(questions)}，没有需要处理的问题")
                return
            questions = questions[skip_questions:]
            print(f"跳过前 {skip_questions} 个问题，剩余 {len(questions)} 个问题需要处理")
        
        if max_questions:
            questions = questions[:max_questions]
            print(f"限制处理前 {max_questions} 个问题")
        
        # 创建输出目录
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            print(f"创建输出目录失败: {e}")
            return
        
        # 分别存储不同状态的轨迹
        accepted_trajectories = []
        rejected_trajectories = []
        failed_trajectories = []
        
        total_planning_tokens = 0
        total_judge_tokens = 0
        total_planning_time = 0
        total_judge_time = 0
        
        print(f"开始并行处理 {len(questions)} 个问题，使用 {max_workers} 个工作线程...")
        print(f"每 {batch_size} 条结果保存一次")
        print(f"API调用失败时最多重试 {max_retries} 次，初始延迟 {retry_delay} 秒")
        
        # 使用线程池并行处理
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_question = {
                executor.submit(self._process_single_question_with_retry, question_data, max_retries, retry_delay): question_data 
                for question_data in questions
            }
            
            # 使用tqdm显示进度
            completed_count = 0
            batch_count = 0
            
            for future in tqdm(concurrent.futures.as_completed(future_to_question), 
                             total=len(questions), desc="处理问题"):
                question_data = future_to_question[future]
                question = question_data['question']
                entity = question_data['entity']
                
                try:
                    result = future.result()
                    
                    # 更新统计信息
                    total_planning_tokens += result.get('planning_tokens', 0)
                    total_judge_tokens += result.get('judgment_tokens', 0)
                    total_planning_time += result.get('planning_time', 0)
                    total_judge_time += result.get('judgment_time', 0)
                    
                    # 根据结果分类
                    if result['status'] == 'ACCEPTED':
                        accepted_trajectories.append(result['trajectory'])
                    elif result['status'] == 'REJECTED':
                        rejected_trajectories.append(result['trajectory'])
                    else:  # FAILED
                        failed_trajectories.append(result['trajectory'])
                    
                    completed_count += 1
                    
                    # 每处理batch_size条结果保存一次
                    if completed_count % batch_size == 0:
                        batch_count += 1
                        start_idx = skip_questions + (batch_count - 1) * batch_size
                        end_idx = skip_questions + batch_count * batch_size - 1
                        
                        # 创建批次目录
                        batch_dir = os.path.join(output_dir, f"planning_results_{start_idx}_{end_idx}")
                        os.makedirs(batch_dir, exist_ok=True)
                        
                        # 保存当前批次的结果
                        self._save_batch_results(
                            batch_dir, 
                            accepted_trajectories, 
                            rejected_trajectories, 
                            failed_trajectories,
                            total_planning_tokens,
                            total_judge_tokens,
                            total_planning_time,
                            total_judge_time,
                            len(questions),
                            skip_questions,
                            batch_count,
                            start_idx,
                            end_idx
                        )
                        accepted_trajectories = [] 
                        rejected_trajectories = []
                        failed_trajectories = []
                        
                        print(f"已保存第 {batch_count} 批次结果到: {batch_dir}")
                        
                except Exception as e:
                    print(f"处理问题 '{question[:50]}...' 时发生错误: {e}")
                    failed_trajectories.append({
                        "question": question,
                        "entity": entity,
                        "error": f"处理过程中发生错误: {str(e)}"
                    })
                    completed_count += 1
        
        # 保存最终结果（剩余不足batch_size的部分）
        if (completed_count % batch_size) > 0:
            final_start_idx = skip_questions + (batch_count * batch_size)
            final_end_idx = skip_questions + len(questions) - 1
            
            # 创建最终批次目录
            final_batch_dir = os.path.join(output_dir, f"planning_results_{final_start_idx}_{final_end_idx}")
            os.makedirs(final_batch_dir, exist_ok=True)
            
            # 保存最终结果
            self._save_batch_results(
                final_batch_dir, 
                accepted_trajectories, 
                rejected_trajectories, 
                failed_trajectories,
                total_planning_tokens,
                total_judge_tokens,
                total_planning_time,
                total_judge_time,
                len(questions),
                skip_questions,
                batch_count + 1,
                final_start_idx,
                final_end_idx
            )
            
            print(f"已保存最终批次结果到: {final_batch_dir}")
        
        # 打印最终统计信息
        self._print_final_statistics(
            len(questions),
            len(accepted_trajectories),
            len(rejected_trajectories),
            len(failed_trajectories),
            total_planning_tokens,
            total_judge_tokens,
            total_planning_time,
            total_judge_time,
            skip_questions
        )
        
        return {
            "total_questions": len(questions),
            "accepted_count": len(accepted_trajectories),
            "rejected_count": len(rejected_trajectories),
            "failed_count": len(failed_trajectories),
            "skip_questions": skip_questions
        }

    def _process_single_question_with_retry(self, question_data: Dict, max_retries: int = 3, base_delay: float = 2.0) -> Dict[str, Any]:
        """
        处理单个问题的内部方法，用于并行处理，带重试机制
        """
        question = question_data['question']
        entity = question_data['entity']
        
        try:
            # 生成规划动作（带重试）
            planning_result = self.generate_planning_action_with_retry(question, max_retries, base_delay)
            
            if not planning_result['success']:
                return {
                    "status": "FAILED",
                    "trajectory": {
                        "question": question,
                        "entity": entity,
                        "error": planning_result.get('error', '规划生成失败')
                    },
                    "planning_tokens": 0,
                    "judgment_tokens": 0,
                    "planning_time": 0,
                    "judgment_time": 0
                }
            
            # 进行评估（带重试）
            judgment_result = self.judge_planning_action_with_retry(question, planning_result, max_retries, base_delay)
            
            # 构建轨迹数据
            trajectory = {
                "question": question,
                "entity": entity,
                "thinking": planning_result['thinking'],
                "content": planning_result['content'],
                "planning_tokens": planning_result['tokens_used'],
                "planning_time": planning_result['processing_time'],
                "judgment_tokens": judgment_result['tokens_used'],
                "judgment_time": judgment_result['processing_time']
            }
            
            # 根据评估结果返回状态
            verdict = judgment_result.get('verdict', 'UNKNOWN')
            if verdict == 'ACCEPT':
                trajectory.update({
                    "score": judgment_result.get('score'),
                    "reasoning": judgment_result.get('reasoning')
                })
                status = "ACCEPTED"
            elif verdict == 'REJECT':
                trajectory.update({
                    "score": judgment_result.get('score'),
                    "reasoning": judgment_result.get('reasoning'),
                    "improvement": judgment_result.get('improvement')
                })
                status = "REJECTED"
            else:
                trajectory.update({
                    "error": judgment_result.get('error', '评估失败')
                })
                status = "FAILED"
            
            return {
                "status": status,
                "trajectory": trajectory,
                "planning_tokens": planning_result['tokens_used'],
                "judgment_tokens": judgment_result['tokens_used'],
                "planning_time": planning_result['processing_time'],
                "judgment_time": judgment_result['processing_time']
            }
            
        except Exception as e:
            return {
                "status": "FAILED",
                "trajectory": {
                    "question": question,
                    "entity": entity,
                    "error": f"处理过程中发生未预期错误: {str(e)}"
                },
                "planning_tokens": 0,
                "judgment_tokens": 0,
                "planning_time": 0,
                "judgment_time": 0
            }

    def _save_batch_results(self, batch_dir: str, accepted: List, rejected: List, failed: List,
                          total_planning_tokens: int, total_judge_tokens: int,
                          total_planning_time: float, total_judge_time: float,
                          total_questions: int, skip_questions: int, batch_count: int,
                          start_idx: int, end_idx: int):
        """保存批次结果"""
        try:
            # 保存元数据
            metadata = {
                "total_questions": total_questions,
                "accepted_count": len(accepted),
                "rejected_count": len(rejected),
                "failed_count": len(failed),
                "acceptance_rate": len(accepted) / total_questions if total_questions > 0 else 0,
                "total_planning_tokens": total_planning_tokens,
                "total_judge_tokens": total_judge_tokens,
                "total_planning_time": total_planning_time,
                "total_judge_time": total_judge_time,
                "processing_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "skip_questions": skip_questions,
                "batch_count": batch_count,
                "start_index": start_idx,
                "end_index": end_idx
            }
            
            with open(os.path.join(batch_dir, "metadata.json"), 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            # 保存接受的轨迹
            with open(os.path.join(batch_dir, "accepted_trajectories.json"), 'w', encoding='utf-8') as f:
                json.dump(accepted, f, indent=2, ensure_ascii=False)
            
            # 保存拒绝的轨迹
            with open(os.path.join(batch_dir, "rejected_trajectories.json"), 'w', encoding='utf-8') as f:
                json.dump(rejected, f, indent=2, ensure_ascii=False)
            
            # 保存失败的轨迹
            with open(os.path.join(batch_dir, "failed_trajectories.json"), 'w', encoding='utf-8') as f:
                json.dump(failed, f, indent=2, ensure_ascii=False)
            
        except Exception as e:
            print(f"保存批次结果文件时发生错误: {e}")
            raise

    def _print_final_statistics(self, total_questions: int, accepted_count: int, rejected_count: int, 
                              failed_count: int, total_planning_tokens: int, total_judge_tokens: int,
                              total_planning_time: float, total_judge_time: float, skip_questions: int):
        """打印最终统计信息"""
        print(f"\n=== 最终处理统计 ===")
        print(f"跳过问题数: {skip_questions}")
        print(f"实际处理问题数: {total_questions}")
        print(f"接受轨迹: {accepted_count}")
        print(f"拒绝轨迹: {rejected_count}")
        print(f"失败轨迹: {failed_count}")
        print(f"接受率: {accepted_count/total_questions:.1%}" if total_questions > 0 else "0%")
        print(f"总规划tokens: {total_planning_tokens}")
        print(f"总评估tokens: {total_judge_tokens}")
        print(f"总规划时间: {total_planning_time:.2f}s")
        print(f"总评估时间: {total_judge_time:.2f}s")

    def _save_results(self, output_dir: str, metadata: Dict, accepted: List, rejected: List, failed: List):
        """保存拆分的结果文件"""
        try:
            # 保存元数据
            with open(os.path.join(output_dir, "metadata.json"), 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            # 保存接受的轨迹
            with open(os.path.join(output_dir, "accepted_trajectories.json"), 'w', encoding='utf-8') as f:
                json.dump(accepted, f, indent=2, ensure_ascii=False)
            
            # 保存拒绝的轨迹
            with open(os.path.join(output_dir, "rejected_trajectories.json"), 'w', encoding='utf-8') as f:
                json.dump(rejected, f, indent=2, ensure_ascii=False)
            
            # 保存失败的轨迹
            with open(os.path.join(output_dir, "failed_trajectories.json"), 'w', encoding='utf-8') as f:
                json.dump(failed, f, indent=2, ensure_ascii=False)
            
            print(f"结果已保存到目录: {output_dir}")
        except Exception as e:
            print(f"保存结果文件时发生错误: {e}")
            raise

    def load_training_data(self, output_dir: str) -> Dict[str, List]:
        """
        加载训练数据（接受轨迹）
        """
        try:
            with open(os.path.join(output_dir, "accepted_trajectories.json"), 'r', encoding='utf-8') as f:
                accepted = json.load(f)
            
            with open(os.path.join(output_dir, "metadata.json"), 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            return {
                "accepted_trajectories": accepted,
                "metadata": metadata
            }
        except Exception as e:
            print(f"加载训练数据失败: {e}")
            return {"accepted_trajectories": [], "metadata": {}}

def main():
    try:
        generator = PlanningActionGenerator()
        
        input_file = "qa_pairs_10000_39999.json"
        output_dir = "/nfsdata/limingye/DeepResearch/Agent/AgentFounder/FAS_data/planning_results_10000_39999"
        
        # 设置跳过的问题数（用于断点续传）
        skip_questions = 0  # 设置为0表示从头开始，设置为N表示跳过前N个问题
        
        # 批次大小
        batch_size = 500  # 每 batch size 条结果保存一次
        
        # 重试参数
        max_retries = 5    # 最大重试次数
        retry_delay = 2.0  # 初始重试延迟（秒），后续重试会指数增加
        
        # 使用并行版本处理所有问题
        metadata = generator.process_all_questions_parallel(
            input_file=input_file,
            output_dir=output_dir,
            max_questions=None,      
            max_workers=100, # 并行数         
            skip_questions=skip_questions, 
            batch_size=batch_size,   
            max_retries=max_retries, # 最大重试次数
            retry_delay=retry_delay  # 初始重试延迟
        )
        
        print(f"\n处理完成！跳过问题数: {skip_questions}")
        print(f"可用于训练的高质量轨迹: {metadata.get('accepted_count', 0)} 个")
    
    except Exception as e:
        print(f"程序执行过程中发生严重错误: {e}")

if __name__ == "__main__":
    main()