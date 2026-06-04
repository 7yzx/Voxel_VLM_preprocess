Please use the following script to download the Matterport3D data: http://kaldir.vc.cit.tum.de/matterport/download_mp.py, download as `mp_download.py`

Some useful info:
Scan data is named by a house hash id. The list of house hash ids is at http://kaldir.vc.cit.tum.de/matterport/v1/scans.txt download as `mp_scans.txt`
Script usage:
- To download the entire Matterport3D release (1.3TB): download-mp.py -o [directory in which to download] 
- To download a specific scan (e.g., 17DRP5sb8fy): download-mp.py -o ../../raw/Matterport --id 17DRP5sb8fy
- To download a specific file type (e.g., *.sens, valid file suffixes listed here): download-mp.py -o [directory in which to download] --type .sens
- *.sens files can be read using the sens-File reader (it's a bit easier to handle than a larger number of separate image files) from `SensorData.py`

## download data

```bash
cd voxel_datasets/sources/Matterport/preprocessing
python mp_download.py -o ../../../raw/Matterport --id 17DRP5sb8fy
```

## 数据格式
matterport的整体数据格参考： @data_organization.md。
我的voxel数据集格式是在 ScanQA上的，参考 @voxel_format.md

图片我只要采样图片，方法参考 ScanQA，@export_sampled_frames.py

最后我需要voxel数据和采样后的图片