import json

def count_json_array_elements_simple(file_path):
    """
    简化的版本，只返回数组元素数量
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        if not isinstance(data, list):
            print("错误：根节点不是数组")
            return -1
            
        return len(data)
        
    except Exception as e:
        print(f"错误：{e}")
        return -1

# 使用示例
file_path = "training_planning_action.json"
count = count_json_array_elements_simple(file_path)
if count >= 0:
    print(f"JSON数组中有 {count} 个元素")