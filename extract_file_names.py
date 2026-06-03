import os

def extract_filenames_to_txt(folder_path, output_file):
    """
    提取指定文件夹中所有文件的文件名（不含后缀）并写入文本文件
    
    参数:
    folder_path: 文件夹路径
    output_file: 输出文本文件路径
    """
    # 获取所有文件名（不含后缀）
    filenames = []
    for file in os.listdir(folder_path):
        if os.path.isfile(os.path.join(folder_path, file)):
            filename_without_extension = os.path.splitext(file)[0]
            filenames.append(filename_without_extension)
    
    # 按数字顺序排序（如果文件名是数字）
    try:
        filenames.sort(key=lambda x: int(x))
    except ValueError:
        # 如果无法转换为数字，则按字符串排序
        filenames.sort()
    
    # 将结果写入文本文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for filename in filenames:
            f.write(f"{filename}.png\n")
    
    print(f"已成功提取 {len(filenames)} 个文件名并保存到 {output_file}")

# 使用示例
if __name__ == "__main__":
    folder_path = "/home/emncepullm/MambaCD/SYSU/train/GT"
    output_file = "/home/emncepullm/MambaCD/SYSU/train.txt"  # 默认输出文件名
    
    # 确保文件夹路径有效
    if not os.path.isdir(folder_path):
        print("错误：指定的路径不是一个有效的文件夹")
    else:
        extract_filenames_to_txt(folder_path, output_file)

