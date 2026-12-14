# 来源、许可与移植记录

本项目是独立的研究用 Python 移植，不是 NASA 官方发布的软件版本。

原始软件：NASA/Caltech MISR INteractive eXplorer（MINX）4.1。
官方仓库：https://github.com/nasa/MINX
对照提交：bc642f7a9428c54e8836bc3ecdeefc9584108b10（2019-07-22）。
该提交在 4.1 发布后删除了旧版说明文档，立体核心仍为 4.1。

原软件 Copyright (c) 2002-2016, California Institute of Technology.
All rights reserved. Based on Government Sponsored Research under contracts
NAS7-1407 and/or NNN12AA01C.
源码文件另注明 Copyright 2007-2019, California Institute of Technology.
U.S. Government Sponsorship acknowledged.

原版完整许可条件、免责声明见本目录 [LICENSE.txt](LICENSE.txt)，原样保留。

## 功能对应

| 原 IDL 文件/函数 | Python 位置 | 移植方式 |
|---|---|---|
| MINX_stereo_height.pro / ComputeGeocentricRadius | geometry.geocentric_radius | 保留公式和常数 |
| ComputeZenithComponents | geometry.zenith_components | 保留有符号角度分量定义 |
| RotateDisparityComponents | geometry.rotate_disparities | 保留旋转公式，输入输出改为最后维度 cross/along |
| GetZeroWindHeight | geometry.zero_wind_heights | 等价向量交点表达式，测试对照原标量公式 |
| GetHeightWindSolutionLine | geometry.height_wind_samples | 保留曲面几何方程 |
| GetSolutionLineEquation | geometry.solution_line_coefficients | NumPy 加权线性拟合 |
| GetSolutionLineIntercept | retrieval.retrieve_point | 保留风向约束求交公式 |
| FindBestValue | consensus.find_consensus | 保留候选评分、阈值、循环选择顺序与权重 |
| GetBestCameraHtWndFit / ComputeHeightsAndWinds | retrieval.retrieve_point | 显式输入、范围筛选、方向筛选和质量输出 |
| MINX_image_match.pro / CorrelatePlume | matching.match_patch | 使用相同相关度量，搜索和亚像素拟合重新实现 |
| 区域批处理 | pipeline / cli | Python 新实现，NPZ 接口 |

## 明确记录的差异

- 所有高度使用米，省去原版函数间米/千米切换；返回高度基准明确区分椭球面和参考像元 AGL。
- 原 FindBestValue 在仅两相机时提前返回，没有填充 NewNdxGood；Python 返回相机成员，
  让后续的两相机筛选可以运行。这个修正意味着该边界情况不是逐句复制。
- 原拟合使用 sqrt(abs(wind)) 作为测量误差；Python 对其权重增加数值下限，
  并保留恒定风速解线，避免零风误差/未定义相关系数导致失败。
- 纯沿轨方向或 abs(slope)>15 显式拒绝；测试发现截断斜率会改变风向并产生数百米偏差。其余近沿轨方向保留三相机要求。
- 不要求跨轨和沿轨有效相机列表逐项相同，而取二者有有效拟合的相机交集。
- NaN/Inf/-9999 统一为缺测；无有效检索结果不输出零高度。
- 图像匹配使用共同有效像元的归一化相关；亚像素优化是二维二次曲面，
  与原 IDL 双阶段搜索和五倍三次插值不相同。
- 增加搜索边缘与多峰歧义检查；尚未移植原坡度检测、配准纠正和完整产品读取。

上述差异需要在真实影像中逐项对照评估。没有宣称复现官方全部输出，
没有新增“无风向联合反演”算法；原版的该研究占位函数未被当作已完成能力移植。

## 真实单案例适配（2026-10-10）

增加脚本读取实际 HDF4 Radiance/RDQI、AGP 和 GMP，九相机首次试算使用蓝波段 1100 m 共网格。
相机视线使用 ENU 向量插值，天底视角修正使用等价 atan2 射线分量，
与原 MINX 的特殊插值/余弦定理实现存在已记录的数值差异。
图像可以保留在 SOM 网格，匹配视差通过显式旋转转入 swath 几何；
此过程已补充独立旋转测试。真实初步结果使用边界框 ROI 与零风假设，
没有宣称完整复现原人工烟羽检索或通过同点精度对照。
