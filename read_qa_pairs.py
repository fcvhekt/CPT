import json

def extract_qa_pairs(input_file, output_file):
    """
    从qa_pairs.json中提取所有question和answer对，并保存到test.json
    """
    try:
        # 读取原始JSON文件
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取所有的question和answer对
        qa_list = []
        
        # 遍历每个实体
        for entity_data in data:
            # 遍历每个实体的qa_pairs
            for qa_pair in entity_data.get('qa_pairs', []):
                qa_list.append({
                    'question': qa_pair.get('question', ''),
                    #'answer': qa_pair.get('answer', '')
                })
        
        # 保存到test.json文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(qa_list, f, indent=2, ensure_ascii=False)
        
        print(f"成功提取 {len(qa_list)} 个QA对到 {output_file}")
        return qa_list
        
    except FileNotFoundError:
        print(f"错误：找不到文件 {input_file}")
        return []
    except json.JSONDecodeError:
        print(f"错误：{input_file} 不是有效的JSON文件")
        return []
    except Exception as e:
        print(f"发生错误：{e}")
        return []

# 使用示例
if __name__ == "__main__":
    input_filename = "qa_pairs.json"
    output_filename = "test.json"
    
    extracted_qa = extract_qa_pairs(input_filename, output_filename)
    