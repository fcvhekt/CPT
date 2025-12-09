import json

with open('FAS_data_58692_17587.json', 'r', encoding='utf-8') as f:
    data = json.load(f)         


if isinstance(data, list):
    top5 = data[:10]
elif isinstance(data, dict):
    top5 = dict(list(data.items())[:5])
else:
    raise TypeError('JSON 根类型既不是 list 也不是 dict')

print(len(data))
with open('top5.json', 'w', encoding='utf-8') as f:
    json.dump(top5, f, ensure_ascii=False, indent=2)

print('已写入 top5.json')