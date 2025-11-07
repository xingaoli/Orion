import os
import json

def count_conversations(root_dir):
    """
    统计指定目录下所有JSON文件中的对话总数
    
    参数:
        root_dir: 要扫描的根目录路径
        
    返回:
        对话总数
    """
    total_conversations = 0
    
    # 遍历所有scenario文件夹
    for scenario_dir in os.listdir(root_dir):
        scenario_path = os.path.join(root_dir, scenario_dir)
        
        # 确保是目录
        if not os.path.isdir(scenario_path):
            continue
            
        # 遍历该scenario目录下的所有JSON文件
        for filename in os.listdir(scenario_path):
            if not filename.endswith('.json'):
                continue
                
            filepath = os.path.join(scenario_path, filename)
            
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 每个JSON文件中的对话数就是列表的长度
                    # total_conversations += len(data)
                    total_conversations += 1
            except Exception as e:
                print(f"Error processing file {filepath}: {e}")
                continue
                
    return total_conversations

if __name__ == '__main__':
    # 指定要统计的目录
    val_dir = 'data/chat-B2D/train'
    
    # 调用函数统计对话数
    conversation_count = count_conversations(val_dir)
    
    print(f"Total conversations in {val_dir}: {conversation_count}")