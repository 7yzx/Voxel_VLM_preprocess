本仓库是 voxel VLM 相关数据集的处理和上传脚本集合。主要包含：




### 主线数据集（当前选择）


- `SQA3D`：继续使用 ScanNet，但问题类型更偏 situated / embodied / spatial reasoning，和 ScanQA 互补。
- `MP3D-EQA + Matterport3D`：引入非 ScanNet indoor 场景，提供 Matterport3D 的 RGB-D、pose、mesh、semantic/instance 底座。
- `NuScenes-QA + nuScenes`：作为 outdoor driving QA，使用 6 camera + LiDAR + ego/camera pose + 3D bbox annotation。

| 数据集 | 场景 | 底层 3D 数据 | 输入形式 | 语义/实例 | Language / QA | 是否可 Voxel 化 | 建议级别 | 官方网址 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ScanQA | 室内 Indoor | ScanNet RGB-D video / mesh / point cloud | 多视角 RGB-D + pose | ScanNet semantic label + instance id | QA，约 40K QA pairs | ✓，ScanNet point/mesh -> voxel | 已有主线 | [ScanQA](https://github.com/ATR-DBI/ScanQA) / [Paper](https://arxiv.org/abs/2112.10482) |
| MP3D-EQA + Matterport3D | 室内 Indoor | Matterport3D RGB-D panorama / mesh / semantic 3D annotation | 多视角 RGB-D + pose | Matterport3D semantic + instance / region-object annotation | Embodied QA | ✓，Matterport mesh / point sample -> voxel | 新增 indoor 2；非 ScanNet，增加域多样性 | [Habitat EQA MP3D](https://aihabitat.org/docs/habitat-lab/habitat.datasets.eqa.mp3d_eqa_dataset.html) / [Matterport3D](https://github.com/niessner/Matterport) |
| NuScenes-QA + nuScenes | 室外 Outdoor | nuScenes 6 cameras + LiDAR + ego pose + 3D bbox | 多视角 camera + LiDAR + pose | category + instance token / 3D bbox，voxel 语义由 bbox 赋值 | Driving QA / spatial QA | ✓，LiDAR -> sparse voxel / BEV voxel | 新增 outdoor | [NuScenes-QA](https://github.com/qiantianwen/NuScenes-QA) / [nuScenes](https://www.nuscenes.org/download) |


## **voxel的数据参考格式** 
以下是scannet的案例，名称不能参考，如`scene0000_00`，需要改成本数据集特有的。主要是数据的结构，

`scene0000_00_voxel_0.1.ply`后面的数据对应不同的voxel_size 
voxel的结构：

- 这 N 行数据中，每一行代表一个体素块（Voxel）。由于我们做了 np.hstack 拼接，每一行的 8 个数值分别代表：

- [:, 0:3] (X, Y, Z): 这是体素的空间坐标。经过前面的处理（通常是除以 voxel_size 后向下取整），这些坐标通常已经变成了离散的整数索引。你可以把它理解为 3D 空间中网格的行、列、层号（比如 [10, 5, -2]），而不是真实的物理米数。

- [:, 3:6] (R, G, B): 颜色通道。也就是这个体素块呈现的颜色（通常是 0-255 的整数）。如果一个体素格子里原本包含了多个真实点，由于前面我们使用了 np.unique(..., return_index=True)，这里保留的是第一个落入该格子的点的颜色。

- [:, 6] (Label): 语义标签（Semantic ID）。比如 3 代表椅子，4 代表桌子。用于语义分割任务。对应的种类在`VLM-3R/vlm_3r_data_process/datasets/ScanNet200/scannet200_constants.py`

- [:, 7] (Instance): 实例 ID（Instance ID）。用于区分同类物体的不同个体。比如场景里有两把椅子，它们的 Label 都是 3，但 Instance ID 可能是 101 和 102。

### 读取voxel

```python

def read_custom_ply(filepath):
    """
    第一步：读取包含自定义 label 和 instance_id 的 PLY 文件
    """
    print(f"正在读取文件: {filepath}")
    with open(filepath, 'rb') as f:
        plydata = PlyData.read(f)
    
    vertex_data = plydata['vertex'].data
    
    # 提取各个字段
    x = vertex_data['x']
    y = vertex_data['y']
    z = vertex_data['z']
    r = vertex_data['red']
    g = vertex_data['green']
    b = vertex_data['blue']
    label = vertex_data['label']
    instance = vertex_data['instance_id']
    
    # 拼装回 N x 8 的矩阵
    voxel_pc = np.vstack((x, y, z, r, g, b, label, instance)).T
    return voxel_pc

```


## 数据目录约定

本项目统一按下面的职责放数据和代码：

```text
Voxel_VLM_preprocess/
├── raw/          # 原始数据和原始 QA 标注，不写处理产物
├── processed/    # 统一处理后的 voxel VLM 训练/验证样本
├── source_repo/  # ScanQA、Matterport、NuScenes-QA 等原仓库代码
└── scripts/      # 本项目自己的轻量下载、转换、校验脚本
```

后续新增数据集时也尽量保持这个结构，避免把生成物写进 `source_repo/`。



请看说明 [使用说明](使用说明.md)