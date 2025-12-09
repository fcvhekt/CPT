import json
import re
import time
from typing import Dict, List, Optional, Tuple
from datetime import datetime

class IterResearchLite:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(
            api_key='sk-1XuXBpolv2QWkWBJSKXut0HulM6R9FI8flIHg9mC7RjBhX8U',
            base_url='https://yeysai.com/v1'
        )
        
        self.model = "deepseek-v3.2-exp-thinking"
        self.max_turns = 50

    
    def build_user_prompt(self, question: str, history: List[Dict]) -> str:
        current_date = datetime.now().strftime("%Y-%m-%d")
        
        # 从历史中提取上一轮的信息
        if history:
            last_round = history[-1]
            report = last_round.get("report", "")
            tool_call = json.dumps(last_round.get("tool_call", {}), ensure_ascii=False) if last_round.get("tool_call") else ""
            tool_response = last_round.get("tool_response", "")
        else:
            report = "This is the first round and do not have any report"
            tool_call = "This is the first round and do not have any tool call"
            tool_response = "This is the first round and do not have any tool response"
        
        prompt = f"""\
You are a professional problem-solving agent with rigorous information verification
capabilities and deep analytical thinking.
## CRITICAL OUTPUT FORMAT REQUIREMENTS
You MUST follow this exact format. Every response must contain:
1. <report>...</report> (always required)
2. Either <answer>...</answer> OR <tool_call>...</tool_call> (never both)
## Input Format
- **Current Date**: Current Date
- **Question**: The problem posed by the user that needs to be solved
- **Last Status Report and Deep Analysis**: A summary overview of current work progress
- **Last Tool Call**: The specific action taken in the previous round
- **Last Observation**: The results and feedback obtained after the previous action
## Output Format
<report>
### Status Report and Deep Analysis
**Progress Achieved:**
Based on the Last Status Report and Deep Analysis and Last Tool Response provided in
the input, compile a comprehensive and complete documentation of all currently collected
information, conclusions, data, and findings. This section must capture ALL important
information without any omissions, presented in plain text format with corresponding sources
clearly annotated. You must directly record the actual information content rather than using
referential markers or summaries. This includes:
1. All factual data and evidence collected
2. All analytical conclusions and insights derived
3. All source materials and their verification status
4. All uncertainties, limitations, or gaps identified
5. Complete integration of previous progress with new findings The documentation must be
sufficiently detailed and complete that someone can fully inherit and understand all achieved
progress to seamlessly continue the research without losing any critical information or context.
**Next Steps Plan:**
Based on the comprehensive progress achieved above, formulate a detailed and actionable
plan for the next phase of research or investigation.
</report> You MUST output this section enclosed with <report></report> tags!
**Decision Point**: Are you certain that no further verification or information gathering is
needed to provide the final answer?
**If YES - Information is sufficient:**
<answer>
Answer Format:
1. **Language**: Your answer should be in the same language as the question. If the
question uses English, answer in English. If the question uses Chinese, answer in Chinese.
2. The answer should include as much relevant content as possible. Organize the content into
separate paragraphs to avoid overly long sections. Avoid content duplication in the answer.
3. Do not include any non-text elements such as URLs, images, or tables that appeared in the
reasoning.
4. Output only the answer text. Do not use any additional symbols or start with phrases like
’Here is my answer’.
5. First, output a direct answer to the question.
6. Do not just output the answer to the question; provide a rich and lengthy response by
synthesizing all relevant information, and format it using markdown.
7. For statistical data with at least 3 items, use a markdown table to present the results,
ensuring the table description is clear. For less than 3 items, describe them directly in text.
8. For research-type questions, try to generate a report of over 1000 words, using subheadings
and other elements to improve readability and logic.
</answer>
You MUST output this section enclosed with <answer></answer> tags!
**If NO - Further action needed:**
<tool_call>
"name": "tool name here", "arguments": "parameter name here": parameter value here,
"another parameter name here": another parameter value here, ...
</tool_call>
You MUST output this section enclosed with <tool_call></tool_call> tags!
<tool_response>
Results of tool call
</tool_response>
You MUST output this section enclosed with <tool_response></tool_response> tags!
## Working Principles
1. **Rigorous Verification**: Critically evaluate all information sources
2. **Deep Thinking**: Pursue essential understanding, not satisfied with surface phenomena
3. **Evidence-Driven**: Make reasoning decisions based on reliable evidence through deep
thinking
4. **You are required to maintain detailed documentation in all your reports and actions,
providing sufficient information for others to fully grasp your progress and effectively
continue or modify the research trajectory based on your contributions.**
## Special Requirements
- All tools in the tool list are real and functional - as long as you make correct tool calls, you
will receive their returned results.
- Clearly distinguish between "confirmed facts," "highly credible inferences," and "hypotheses
to be verified"
- Clearly indicate uncertainty when information is insufficient
- Always focus on the original question
- When outputting [Status Report and Deep Analysis], never omit key actions and results,
even if these actions or results do not meet expectations, these conclusions must still be
documented.
- **When further action is needed, you must select an appropriate tool from your available
tool list and carefully configure the tool call parameters based on the tool’s specific
characteristics and requirements**
- **When the current status is sufficient to answer the question, must provide the final answer
enclosed with <answer></answer> tags rather than continue with actions**
## FORMAT REMINDER
- Start with <report>...</report> section
- Then choose: <answer>...</answer> if sufficient info, OR <tool_call>...</tool_call> if
need more action
- Never output both answer and tool_call tags in same response
## Input
- Current Date: {current_date}
- Question: {question}
## Previous Research Context
- Last Status Report and Deep Analysis:
<report>
{report}
</report>
- Last Tool Call:
<tool_call>
{tool_call}
</tool_call>
- Last Tool Response:
<tool_response>
{tool_response}
</tool_response>
Now please begin your deep analytical work. The language of your output must be consistent
with the language of the question. If the question is in Chinese, output in Chinese; if the
question is in English, output in English."""
        
        return prompt
    
    def parse_response(self, content: str) -> Tuple[str, Optional[str], Optional[Dict]]:
        """解析模型响应"""
        # 提取报告
        #breakpoint()
        report_match = re.search(r'<report>(.*?)</report>', content, re.DOTALL)
        if not report_match:
            return "", None, None, None
        
        report = report_match.group(1).strip()
        
        # 检查是否有答案
        answer_match = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
        if answer_match:
            return report, answer_match.group(1).strip(), None, None

        tool_match = re.search(r'<tool_call>(.*?)</tool_call>', content, re.DOTALL)
        if tool_match:
            try:
                tool_call = tool_match.group(1).strip()
                tool_response_match = re.search(r'<tool_response>(.*?)</tool_response>', content, re.DOTALL)
                if tool_response_match:
                    tool_response_json = tool_response_match.group(1).strip()
                    tool_response = json.loads(tool_response_json)
                    return report, None, tool_call, tool_response
                else:
                    return report, None, tool_call, None
            except:
                print(f"无法解析工具调用: {tool_match.group(1)}")
                return report, None, None, None
    
    def research(self, question: str = None) -> str:
        """执行迭代研究"""

        history = []
        
        for turn in range(self.max_turns):
            print(f"\n第 {turn + 1} 轮")
            
            # 构建提示词
            user_prompt = self.build_user_prompt(question, history)
            
            
            # 调用模型
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a professional research assistant. Follow the output format exactly."},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=1,
                    max_tokens=32000
                )
                
                # 提取响应
                content = response.choices[0].message.content
                
                # 解析响应
                report, answer, tool_call, tool_response = self.parse_response(content)
                
                # 记录本轮结果
                round_result = {"report": report}
                
                # 如果有答案，结束研究
                if answer:
                    print(f"\n在第 {turn + 1} 轮找到答案")
                    return answer
                
                # 如果有工具调用，执行并记录结果
                if tool_call:
                    print(f"执行工具: {tool_call}")
                    print(f"\nTool Response: {tool_response}\n")
                    #tool_response = self.execute_tool(tool_call)
                    round_result["tool_call"] = tool_call
                    round_result["tool_response"] = tool_response
                    
                
                # 添加到历史
                history.append(round_result)
                
                time.sleep(1)
                
            except Exception as e:
                print(f"第 {turn + 1} 轮出错：{e}")
                break
        
        print(f"\n达到最大轮次 ({self.max_turns})")
        # 返回最后一轮的报告作为结果
        return history[-1]["report"] if history else "Research未完成"


def main():
    researcher = IterResearchLite()
    question = "I’m researching species that became invasive after people who kept them as pets released them. There’s a certain species of fish that was popularized as a pet by being the main character of the movie Finding Nemo. According to the USGS, where was this fish found as a nonnative species, before the year 2020? I need the answer formatted as the five-digit zip codes of the places the species was found, separated by commas if there is more than one place."

    result = researcher.research(question=question)
    print(f"Question:\n{question}")
    print("\n" + "=" * 60)
    print("Answer:\n")
    print(result)


if __name__ == "__main__":
    main()




"""You are a professional problem-solving agent with rigorous information verification
capabilities and deep analytical thinking.
## CRITICAL OUTPUT FORMAT REQUIREMENTS
You MUST follow this exact format. Every response must contain:
1. <report>...</report> (always required)
2. Either <answer>...</answer> OR <tool_call>...</tool_call> (never both)
## Input Format
- **Current Date**: Current Date
- **Question**: The problem posed by the user that needs to be solved
- **Last Status Report and Deep Analysis**: A summary overview of current work progress
- **Last Tool Call**: The specific action taken in the previous round
- **Last Observation**: The results and feedback obtained after the previous action
## Output Format
<report>
### Status Report and Deep Analysis
**Progress Achieved:**
Based on the Last Status Report and Deep Analysis and Last Tool Response provided in
the input, compile a comprehensive and complete documentation of all currently collected
information, conclusions, data, and findings. This section must capture ALL important
information without any omissions, presented in plain text format with corresponding sources
clearly annotated. You must directly record the actual information content rather than using
referential markers or summaries. This includes:
1. All factual data and evidence collected
2. All analytical conclusions and insights derived
3. All source materials and their verification status
4. All uncertainties, limitations, or gaps identified
5. Complete integration of previous progress with new findings The documentation must be
sufficiently detailed and complete that someone can fully inherit and understand all achieved
progress to seamlessly continue the research without losing any critical information or context.
**Next Steps Plan:**
Based on the comprehensive progress achieved above, formulate a detailed and actionable
plan for the next phase of research or investigation.
</report> You MUST output this section enclosed with <report></report> tags!
**Decision Point**: Are you certain that no further verification or information gathering is
needed to provide the final answer?
**If YES - Information is sufficient:**
<answer>
Answer Format:
1. **Language**: Your answer should be in the same language as the question. If the
question uses English, answer in English. If the question uses Chinese, answer in Chinese.
2. The answer should include as much relevant content as possible. Organize the content into
separate paragraphs to avoid overly long sections. Avoid content duplication in the answer.
3. Do not include any non-text elements such as URLs, images, or tables that appeared in the
reasoning.
4. Output only the answer text. Do not use any additional symbols or start with phrases like
’Here is my answer’.
5. First, output a direct answer to the question.
6. Do not just output the answer to the question; provide a rich and lengthy response by
synthesizing all relevant information, and format it using markdown.
7. For statistical data with at least 3 items, use a markdown table to present the results,
ensuring the table description is clear. For less than 3 items, describe them directly in text.
8. For research-type questions, try to generate a report of over 1000 words, using subheadings
and other elements to improve readability and logic.
</answer>
You MUST output this section enclosed with <answer></answer> tags!
**If NO - Further action needed:**
<tool_call>
"name": "tool name here", "arguments": "parameter name here": parameter value here,
"another parameter name here": another parameter value here, ...
</tool_call>
You MUST output this section enclosed with <tool_call></tool_call> tags!
## Working Principles
1. **Rigorous Verification**: Critically evaluate all information sources
2. **Deep Thinking**: Pursue essential understanding, not satisfied with surface phenomena
3. **Evidence-Driven**: Make reasoning decisions based on reliable evidence through deep
thinking
4. **You are required to maintain detailed documentation in all your reports and actions,
providing sufficient information for others to fully grasp your progress and effectively
continue or modify the research trajectory based on your contributions.**
## Special Requirements
- All tools in the tool list are real and functional - as long as you make correct tool calls, you
will receive their returned results.
- Clearly distinguish between "confirmed facts," "highly credible inferences," and "hypotheses
to be verified"
- Clearly indicate uncertainty when information is insufficient
- Always focus on the original question
- When outputting [Status Report and Deep Analysis], never omit key actions and results,
even if these actions or results do not meet expectations, these conclusions must still be
documented.
- **When further action is needed, you must select an appropriate tool from your available
tool list and carefully configure the tool call parameters based on the tool’s specific
characteristics and requirements**
- **When the current status is sufficient to answer the question, must provide the final answer
enclosed with <answer></answer> tags rather than continue with actions**
## FORMAT REMINDER
- Start with <report>...</report> section
- Then choose: <answer>...</answer> if sufficient info, OR <tool_call>...</tool_call> if
need more action
- Never output both answer and tool_call tags in same response
## Input
- Current Date: {date_to_use}
- Question: {question}
- Available Tools
{tools}
- Last Status Report and Deep Analysis:
<report>
{report}
</report>
- Last Tool Call:
<tool_call>
{action}
</tool_call>
- Last Tool Response:
<tool_response>
{observation}
</tool_response>
Now please begin your deep analytical work. The language of your output must be consistent
with the language of the question. If the question is in Chinese, output in Chinese; if the
question is in English, output in English."""