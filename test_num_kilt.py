import json

def count_json_array_records(input_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
        if isinstance(data, list):
            return len(data)
        elif isinstance(data, dict):
            return len(data)
        else:
            return 1

# 使用函数统计JSON文件中的数据条数
record_count = count_json_array_records('/nfsdata/limingye/KILT/kilt_knowledgesource.json')
print(f"JSON文件中共有 {record_count} 条数据")