import pandas as pd
import json

# 读取JSON文件
with open('FAS_data_33682_17587.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    data = [item for item in data if len(item) > 0]

# 将JSON数据转换为DataFrame
df = pd.DataFrame({"messages":data})

# 将DataFrame保存为Parquet文件
df.to_parquet('FAS_data_33682_17587.parquet', engine='pyarrow', index=False)