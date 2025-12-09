import json

def extract_and_save_full_content(input_file, output_file=None):
    """
    从JSON文件完整提取所有内容，可保存到新文件
    """
    with open(input_file, 'r', encoding='utf-8') as file:
        data = json.load(file)
    print("Already load!")
    results = []
    
    # 处理单个JSON对象
    if isinstance(data, dict) and 'wikipedia_title' in data:
        entity = data.get('wikipedia_title', 'unknown_entity')
        knowledge_list = data.get('text', [])
        results.append({
            'entity': entity,
            'knowledge': knowledge_list
        })
    
    # 处理JSON数组
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and 'wikipedia_title' in item:
                entity = item.get('wikipedia_title', 'unknown_entity')
                knowledge_list = item.get('text', [])
                results.append({
                    'entity': entity,
                    'knowledge': knowledge_list
                })
    
    # 打印完整内容
    """for i, result in enumerate(results, 1):
        print(f"\n{'='*60}")
        print(f"实体 {i}: {result['entity']}")
        print(f"{'='*60}")
        
        for j, knowledge in enumerate(result['knowledge'], 1):
            print(f"\n段落 {j}:")
            print(knowledge)  # 完整显示，不截断
            print("-" * 40)"""
    
    # 可选：保存到新文件
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {output_file}")
    
    return results

# 使用示例
results = extract_and_save_full_content('subset_40000_99999.json', 'extracted_results_40000_99999.json')