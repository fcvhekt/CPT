import json
# 读取原JSON文件并取第一个元素保存到val.json
with open('training_reasoning_action.json', 'r') as f:
    data = json.load(f)
    with open('val_reasoning.json', 'w') as out:
        json.dump([data[0]], out, indent=2)