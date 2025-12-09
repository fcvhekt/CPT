import json
import time
import re
import os
from typing import List, Dict, Any, Tuple
from openai import OpenAI

class PlanningActionGenerator:
    def __init__(self):
        # 初始化API客户端
        self.client = OpenAI(
            api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',
            base_url='https://yeysai.com/v1'
        )
        
        # 规划动作生成提示词（使用deepseek）
        self.planning_prompt_template = """\
You are a professional AI assistant skilled in analyzing complex problems and planning solutions. Please analyze the following question and generate a first-step trajectory.

Question: {question}

Please generate:
1. Initial problem analysis (problem decomposition, information requirements identification)
2. First-step action prediction (specific tool invocation or reasoning step)

**Important**: You don't actually need to call the tool; you just need to return the thought process before the first tool call and the tool along with its parameters that need to be called in the first step. You don't need to return the result after the first tool call or any subsequent content.


Requirements:
- Analysis should be in-depth, identifying the core challenges and required information.
- First action should be specific and explicit, indicating the tool to use and its parameters.
- Do not generate complete solutions, only the first step of reasoning and tool call.

Output format:
<analysis>
[Detailed problem analysis and information requirements identification]
</analysis>
<first_action>
[Specific first tool invocation and its parameters]
</first_action>
"""
        
        # LLM-as-Judge评估提示词（使用gemini）
        self.judge_prompt_template = """\
Act as an expert AI planning evaluator. Assess the quality of this first-step planning trajectory.

QUESTION: {question}
INITIAL ANALYSIS: {analysis}
FIRST ACTION: {first_action}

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

    def generate_planning_action(self, question: str) -> Dict[str, Any]:
        """
        使用deepseek-v3.2-exp-thinking生成规划动作
        """
        prompt = self.planning_prompt_template.format(question=question)
        
        messages = [
            {
                "role": "system",
                "content": """\
# General Objective

You accomplish a given task iteratively, breaking it down into clear steps and working through them methodically.

## Task Strategy

1. **Analyze the user's request** to clarify the task objective, break it down into clear sub-goals, and arrange them in logical order.
2. **If the task does not require tool use, think step by step and answer the user directly.**
3. **If the task requires tool use, develop a concise step-by-step plan** (e.g., 1., 2., 3.), with each step corresponding to a specific sub-goal, obey tool-use guidelines to solve the task.
4. For the sub-goals can be answered parrallelly, you can call search tool with multiple queries in the first step to solve them at the same time.
5. If user asks you to just generate the first-step reasoning and tool call, please just give the **Initial Problem Analysis** and the **First-step Action Prediction**.

## Tool-Use Guidelines
5. **Call only one tool per step**, prioritizing the tool that best advances the current sub-goal.
6. **After each tool call, stop responding immediately** and wait for user feedback or tool results. Do not assume results or continue analysis.
7. **Extract and summarize key information from tool results** to inform the next step.
8. **Adjust your plan promptly when new information or challenges arise**, ensuring all sub-goals are covered and nothing is missed.
9. **For key conclusions, you must cross-validate using multiple tools or methods** to ensure the accuracy and consistency of the answer.
10. **After you have verified the answer, output the final answer in the specified format**. Make sure all the condition in the user question are verified and met.
11.**For the search tool**: You can give queries to the search tool, you can search one goal with multiple different queries at the same time, and you can also search for different goals with different queries at the same time.

## Answer Format
- **Answers should be direct and concise**, preferably using single words, numbers with commas and unit, or brief phrases.
- **Strictly follow the format requirements**, wrapping the final answer in `<answer></answer>` tags.

**Your goal: Minimize unnecessary thinking, act decisively, continuously use tools to gather information, and cross-validate with multiple tools until you can confidently provide the most concise and accurate answer.**

# Tools

You have access to the following tools:

### search
- Description: Perform Google web searches then returns a string of the top search results. Accepts multiple queries.
- Parameters:
{"title": "search", "properties": {"query": {"type": "array", "items": {"type": "string", "description": "The search query."}, "minItems": 1, "description": "The list of search queries."}}, "required": ["query"]}

### visit
- Description: Visit webpage(s) and return the summary of the content.
- Parameters:
{"title": "visit","properties": {"url": {"type": "array", "items": {"type": "string"}, "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs."}, "goal": {"type": "string", "description": "The specific information goal for visiting webpage(s)."}}, "required": ["url", "goal"]}

IMPORTANT: ALWAYS adhere to this exact format for tool use:
<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>tool_call_name<｜tool▁sep｜>tool_call_arguments<｜tool▁call▁end｜>{additional_tool_calls}<｜tool▁call▁end｜>

Where:
- `tool_call_name` must be an exact match to one of the available tools
- `tool_call_arguments` must be valid JSON that strictly follows the tool's Parameters Schema
- Only one tool call is allowed per responses"""
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        try:
            start_time = time.time()
            
            response = self.client.chat.completions.create(
                messages=messages,
                model="deepseek-v3.2-exp-thinking",
                temperature=0.3
            ).model_dump()
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            content = response['choices'][0]['message']['content']
            tokens = response['usage']['total_tokens']
            
            # 解析响应内容
            analysis = self._extract_between_tags(content, "analysis")
            first_action = self._extract_between_tags(content, "first_action")
            
            return {
                "success": True,
                "analysis": analysis,
                "first_action": first_action,
                "tokens_used": tokens,
                "processing_time": processing_time
            }
            
        except Exception as e:
            print(f"生成规划动作失败: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def judge_planning_action(self, question: str, planning_action: Dict) -> Dict[str, Any]:
        """
        使用gemini-2.5-pro进行LLM-as-Judge评估
        """
        prompt = self.judge_prompt_template.format(
            question=question,
            analysis=planning_action.get('analysis', ''),
            first_action=planning_action.get('first_action', '')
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
        
        try:
            start_time = time.time()
            
            response = self.client.chat.completions.create(
                messages=messages,
                model="gemini-2.5-pro",
                temperature=0.1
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
            print(f"评估规划动作失败: {e}")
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

    def process_all_questions(self, input_file: str, output_dir: str, max_questions: int = None):
        """
        处理所有问题：生成规划动作并进行评估，输出拆分文件
        """
        # 提取问题
        questions = self.extract_questions(input_file)
        
        if not questions:
            print("没有找到可处理的问题")
            return
        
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
        
        print(f"开始处理 {len(questions)} 个问题...")
        
        for i, question_data in enumerate(questions):
            question = question_data['question']
            entity = question_data['entity']
            
            print(f"处理问题 {i+1}/{len(questions)}: {question[:80]}...")
            
            try:
                # 生成规划动作
                planning_result = self.generate_planning_action(question)
                total_planning_tokens += planning_result.get('tokens_used', 0)
                total_planning_time += planning_result.get('processing_time', 0)
                
                if not planning_result['success']:
                    print(f"  规划动作生成失败")
                    failed_trajectories.append({
                        "question": question,
                        "entity": entity,
                        "error": planning_result.get('error', '未知错误')
                    })
                    continue
                
                # 进行评估
                judgment_result = self.judge_planning_action(question, planning_result)
                total_judge_tokens += judgment_result.get('tokens_used', 0)
                total_judge_time += judgment_result.get('processing_time', 0)
                
                # 构建轨迹数据
                trajectory = {
                    "question": question,
                    "entity": entity,
                    "analysis": planning_result['analysis'],
                    "first_action": planning_result['first_action'],
                    "planning_tokens": planning_result['tokens_used'],
                    "planning_time": planning_result['processing_time'],
                    "judgment_tokens": judgment_result['tokens_used'],
                    "judgment_time": judgment_result['processing_time']
                }
                
                # 根据评估结果分类存储
                verdict = judgment_result.get('verdict', 'UNKNOWN')
                if verdict == 'ACCEPT':
                    trajectory.update({
                        "score": judgment_result.get('score'),
                        "reasoning": judgment_result.get('reasoning')
                    })
                    accepted_trajectories.append(trajectory)
                    print(f"  ✓ 接受")
                elif verdict == 'REJECT':
                    trajectory.update({
                        "score": judgment_result.get('score'),
                        "reasoning": judgment_result.get('reasoning'),
                        "improvement": judgment_result.get('improvement')
                    })
                    rejected_trajectories.append(trajectory)
                    print(f"  ✗ 拒绝")
                else:
                    trajectory.update({
                        "error": judgment_result.get('error', '评估失败')
                    })
                    failed_trajectories.append(trajectory)
                    print(f"  ! 评估失败")
                
            except Exception as e:
                print(f"  处理问题过程中发生未预期错误: {e}")
                failed_trajectories.append({
                    "question": question,
                    "entity": entity,
                    "error": f"处理过程中发生未预期错误: {str(e)}"
                })
                continue
            
            # 避免API速率限制
            try:
                time.sleep(1)
            except Exception as e:
                print(f"  等待过程中发生错误: {e}")
                # 继续处理下一个问题，不中断
        
        # 保存元数据
        metadata = {
            "total_questions": len(questions),
            "accepted_count": len(accepted_trajectories),
            "rejected_count": len(rejected_trajectories),
            "failed_count": len(failed_trajectories),
            "acceptance_rate": len(accepted_trajectories) / len(questions) if len(questions) > 0 else 0,
            "total_planning_tokens": total_planning_tokens,
            "total_judge_tokens": total_judge_tokens,
            "total_planning_time": total_planning_time,
            "total_judge_time": total_judge_time,
            "processing_date": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # 保存所有文件
        try:
            self._save_results(output_dir, metadata, accepted_trajectories, rejected_trajectories, failed_trajectories)
        except Exception as e:
            print(f"保存结果文件失败: {e}")
            return
        
        # 打印统计信息
        self._print_statistics(metadata)
        
        return metadata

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
            raise  # 重新抛出异常，让调用方处理

    def _print_statistics(self, metadata: Dict):
        """打印处理统计信息"""
        print(f"\n=== 处理统计 ===")
        print(f"总问题数: {metadata.get('total_questions', 0)}")
        print(f"接受轨迹: {metadata.get('accepted_count', 0)}")
        print(f"拒绝轨迹: {metadata.get('rejected_count', 0)}")
        print(f"失败轨迹: {metadata.get('failed_count', 0)}")
        print(f"接受率: {metadata.get('acceptance_rate', 0):.1%}")
        print(f"总规划tokens: {metadata.get('total_planning_tokens', 0)}")
        print(f"总评估tokens: {metadata.get('total_judge_tokens', 0)}")
        print(f"总规划时间: {metadata.get('total_planning_time', 0):.2f}s")
        print(f"总评估时间: {metadata.get('total_judge_time', 0):.2f}s")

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
        
        input_file = "qa_pairs.json"
        output_dir = "/nfsdata/limingye/DeepResearch/Agent/AgentFounder/FAS_data/planning_results"  #文件夹路径，代码会在此目录下创建4个json文件
        
        # 处理所有问题
        metadata = generator.process_all_questions(
            input_file=input_file,
            output_dir=output_dir,
            max_questions=None  # 测试时可设为较小数值
        )
        
        # 加载训练数据示例
        training_data = generator.load_training_data(output_dir)
        print(f"\n可用于训练的高质量轨迹: {len(training_data['accepted_trajectories'])} 个")
    
    except Exception as e:
        print(f"程序执行过程中发生严重错误: {e}")

if __name__ == "__main__":
    main()