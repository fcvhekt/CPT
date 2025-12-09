import json
import os
from itertools import zip_longest

def mix_json_files(file1, file2, output_file):

    # 检查文件是否存在
    if not os.path.exists(file1):
        print(f"错误: 文件 '{file1}' 不存在!")
        return False
    if not os.path.exists(file2):
        print(f"错误: 文件 '{file2}' 不存在!")
        return False
    
    try:
        # 读取第一个JSON文件
        with open(file1, 'r', encoding='utf-8') as f:
            data1 = json.load(f)
        
        # 读取第二个JSON文件
        with open(file2, 'r', encoding='utf-8') as f:
            data2 = json.load(f)
        
        print(f"文件1: {len(data1)} 个元素")
        print(f"文件2: {len(data2)} 个元素")
        
        
        # 均匀混合两个列表
        mixed_data = uniform_mix(data1, data2)
        
        # 写入输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(mixed_data, f, ensure_ascii=False, indent=2)
        
        print(f"混合完成!")
        print(f"输出文件: {output_file}")
        print(f"总元素数: {len(mixed_data)}")
        
        return True
        
    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        return False


def uniform_mix(list1, list2):
    """
    均匀混合两个列表
    
    使用交替插入的方式，当两个列表长度不同时，
    较长的列表会均匀地分布在混合结果中
    """
    mixed = []
    len1, len2 = len(list1), len(list2)
    
    # 计算步长，确保均匀分布
    if len1 >= len2:
        step = len1 / (len2 + 1) if len2 > 0 else 1
        idx1, idx2 = 0, 0
        
        while idx1 < len1 or idx2 < len2:
            # 插入list1的元素
            if idx1 < len1:
                mixed.append(list1[idx1])
                idx1 += 1
            
            # 在适当位置插入list2的元素
            if idx2 < len2 and idx1 >= (idx2 + 1) * step:
                mixed.append(list2[idx2])
                idx2 += 1
    else:
        step = len2 / (len1 + 1) if len1 > 0 else 1
        idx1, idx2 = 0, 0
        
        while idx1 < len1 or idx2 < len2:
            # 插入list2的元素
            if idx2 < len2:
                mixed.append(list2[idx2])
                idx2 += 1
            
            # 在适当位置插入list1的元素
            if idx1 < len1 and idx2 >= (idx1 + 1) * step:
                mixed.append(list1[idx1])
                idx1 += 1
    
    return mixed


if __name__ == "__main__":
    FILE1 = "training_planning_action.json"  
    FILE2 = "training_reasoning_action.json"  
    OUTPUT_FILE = "FAS_data_33682_17587.json"  
    
    # 执行混合
    success = mix_json_files(FILE1, FILE2, OUTPUT_FILE)
    
    if success:
        # 验证输出文件
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                output_data = json.load(f)
            
            print(f"\n验证结果:")
            print(f"输出文件元素数: {len(output_data)}")
            
            with open(FILE1, 'r', encoding='utf-8') as f:
                original1 = json.load(f)
            
            # 简单验证混合效果
            print(f"混合比例: 文件1约占 {len(original1)/len(output_data)*100:.1f}%")
            
        except Exception as e:
            print(f"验证输出文件时出错: {e}")