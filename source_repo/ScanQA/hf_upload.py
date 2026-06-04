
from huggingface_hub import HfApi,login

login(token="")  # 替换为你的 Hugging Face token

api = HfApi()

# 替换为你电脑上实际的文件夹路径，例如 "C:/Users/Data/My_Voxel_Data" 或 "./processed_data"
# local_folder_path = "preprocessing" 

# print("开始上传...")

# api.upload_folder(
#     folder_path=local_folder_path,
#     repo_id="Yezixiao/ScanQA_voxel_data", # 你创建好的仓库 ID
#     repo_type="dataset",               # 极其重要：必须指定为 dataset，否则会默认传到 model 仓库报错
#     path_in_repo=local_folder_path,                # 可选：如果你想传到仓库里的特定子目录（比如 "data/"），可以修改这里。默认 "." 是传到根目录
# )

api.upload_file(
    path_or_fileobj="preprocessing/vis_data_my.py",          # 替换为你实际的 README.md 文件路径
    path_in_repo="preprocessing/vis_data_my.py",            # 告诉 HF 这个文件在仓库里叫什么名字（必须写 README.md）
    repo_id="Yezixiao/ScanQA_voxel_data",   # 你的仓库 ID
    repo_type="dataset",                 # 同样必须指定为 dataset
    commit_message="Update README via Python API" # 可选的提交信息
)
print("上传成功！")