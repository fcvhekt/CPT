import json

def simple_jsonl_to_json(jsonl_file, json_file):

    data = []
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"转换完成: {jsonl_file} -> {json_file}")
    print(f"转换了 {len(data)} 条数据")

simple_jsonl_to_json("yunsong_planning_action.jsonl", "yunsong_planning_action.json")