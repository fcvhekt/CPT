import json

def extract_first_n_items_jsonl(input_file, output_file, n=5, k=0):
    """
    处理JSON Lines格式（每行一个JSON对象）
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
        n: 要提取的数据条数
        k: 要跳过的前k条数据（默认0）
    """
    result = []
    skipped_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:  
                continue
                
            try:
                item = json.loads(line)
                
                # 跳过前k条数据
                if skipped_count < k:
                    skipped_count += 1
                    continue
                
                result.append(item)
                
                if len(result) >= n:
                    break
                    
            except json.JSONDecodeError as e:
                print(f"跳过无效JSON行 {i+1}: {e}")
                continue
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"成功跳过前 {skipped_count} 条数据，提取了 {len(result)} 条数据到 {output_file}")

# 跳过前k条，提取接下来的n条
extract_first_n_items_jsonl(
    '/nfsdata/limingye/KILT/kilt_knowledgesource.json',
    '/nfsdata/limingye/DeepResearch/Agent/AgentFounder/subset_40000_99999.json',
    n=60000,
    k=40000
)