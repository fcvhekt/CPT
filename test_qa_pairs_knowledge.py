import json
import ijson
import time


def compare_jsonl_and_json_streaming(jsonl_file, json_file):
    differences = []
    with open(jsonl_file, 'r', encoding='utf-8') as f_jsonl, open(json_file, 'r', encoding='utf-8') as f_json:
        # 使用ijson解析JSON数组中的每个对象
        json_objects = ijson.items(f_json, 'item')
        for idx, (jsonl_line, json_obj) in enumerate(zip(f_jsonl, json_objects)):
            jsonl_line = jsonl_line.strip()
            if not jsonl_line:
                continue

            try:
                jsonl_obj = json.loads(jsonl_line)
            except json.JSONDecodeError as e:
                print(f"JSONL文件第{idx+1}行解析错误: {e}")
                continue

            entity1 = jsonl_obj.get('Entity')
            entity2 = json_obj.get('entity')

            print(entity1,entity2,entity1==entity2)
            time.sleep(1)


        # 尝试读取下一个对象
        try:
            next_item = next(json_objects)
            # 如果成功，说明JSON数组还有元素
            print("警告: JSON数组元素个数超过JSONL文件行数")
        except StopIteration:
            # 正常结束，说明两个文件元素个数相同
            pass

    return differences

# 使用示例
differences = compare_jsonl_and_json_streaming('reformulated_knowledge.jsonl', 'qa_pairs.json')