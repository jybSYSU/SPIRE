# MINX Python 核心移植（minxpy v0.1）

这是 NASA MINX 4.1 的 Python 立体高度/风速核心移植与批处理原型。
目前可以从准备好的多相机影像或视差数组运行测高，独立于 IDL、FireVert 和 smoke_profile。
运行依赖只有 NumPy；测试依赖 pytest。

**当前定位：可运行的算法核心；已增加一个真实 MISR HDF4 案例适配与零风试算，真实场景精度对照尚未完成。**
NASA 原版保留在相邻的 `../MINX/`，这里的文件不会替换原版。

## 快速运行

在项目根目录执行：

```bash
cd PlumeHeightProject/code/minx_python
python -m minxpy demo --out examples/demo_run
python -m minxpy retrieve examples/demo_run/demo_input.npz --out results/disparity_demo
python -m minxpy images examples/image_demo/image_input.npz --out results/image_demo --stride 1 --patch-size 11 --search-radius 12 5
pytest -q
```

也可安装为本地包（安装依赖需要环境已有对应包或可访问软件源）：

```bash
python -m pip install -e .
minxpy demo --out results/demo
```

程序退出码：0 表示至少有一个有效检索点；3 表示处理完成但没有有效点；
2 表示参数/输入错误。没有有效点时仍会保存诊断输出。

## 已实现的流程

```mermaid
flowchart LR
    A[准备好的多相机影像与烟羽掩膜] --> B[归一化相关匹配]
    B --> C[亚像素视差与匹配质量]
    D[准备好的视差] --> E[曲面地球几何]
    C --> E
    F[地形、相机角度、拍摄时间] --> E
    E --> G[零风高度]
    E --> H[高度与风速解线]
    I[烟羽输送方向] --> H
    H --> J[多相机一致性筛选]
    G --> K[逐点结果、质量标志、诊断文件]
    J --> K
```

- 曲面地球几何：保留 MINX 地球半径常数及沿轨视线交点计算。
- 高度—风速关系：保留 0、5、10、15、20 km 五个试探高度与加权线性拟合。
- 风向约束：利用输入输送方向求每相机高度和跨轨/沿轨风速。
- 多相机筛选：移植 MINX 的范围评分、阈值和相关系数平方权重。
- 图像匹配：NumPy 归一化相关、缺测像元处理、二维二次曲面亚像素拟合；
  拒绝低相关、搜索边缘和歧义峰。
- 批处理：按给定烟羽掩膜采样；可直接读取预计算视差。
- 输出：逐点 CSV、包含相机诊断的 NPZ、参数与质量统计 JSON。

这些匹配和批处理接口是 Python 新实现。原版两阶段搜索、三次插值、
坡度检测、配准纠正与 GUI 尚未逐项移植，不能声称完整等价替代 MINX。

## 坐标、单位与高度定义

这部分决定真实影像接入后结果是否正确：

| 项 | 约定 |
|---|---|
| 相机顺序（默认） | Df、Cf、Bf、Af、An、Aa、Ba、Ca、Da；An 索引 4 |
| 相机数量 | 可使用任意相机子集，须同时指定正确的 reference_index |
| 数组方向 | 图像为 [row, col]；row 向下、col 向右 |
| 视差方向 | 分量顺序 cross、along；比较相机相对参考相机，向右/向上为正 |
| 相机角度 | swath 坐标下有正负号的跨轨/沿轨天顶角分量，单位度 |
| 相机时间 | 比较相机减参考相机，单位秒；前视负、后视正、参考为零 |
| 像元大小 | 公共网格的真实像元大小，单位米；默认 275 |
| 输入地形 | 相对于计算所用局部椭球面的高度，单位米 |
| height_ellipsoid_m | 反演得到的局部椭球面以上高度 |
| height_agl_m | 上述高度减参考影像该点的地形高度 |
| 输送方向 | 从 swath 向上方向开始顺时针计角，0 向上、90 向右，表示吹向 |
| 缺测值 | NaN、Inf、MINX 的 -9999；输出 CSV 中缺测数字为空 |

不能直接把气象“风从何处来”的方位角当作此处的“输送到何处去”。
若已有地理风向，先转换为输送方向，再转换到当地 swath 坐标。

原生 MISR 的相机方位角是地面到相机方向，MINX 加载时会反转。
`zenith_components` 接收的是已经反转后的相机到地面方向，
并且仿照原版生成有符号角度分量。

`rotate_disparities` 用于 SOM → swath 的视差旋转；它不会自动旋转影像，
也不会自动完成地理风向或原生相机几何的变换。

AGL 使用参考像元地形，不能直接等同于所有 MERLIN 汇总字段。
MINX 文本的 `Median ht (m > fire)` 使用火源地形；
山地比较时，应在同一高度基准下重新聚合。椭球面高度转海拔也需统一基准。
当前输出为有效采样点的统计，不能解释为气溶胶质量高度或垂直质量分布。

不提供 wind_direction_deg 时，明确执行零风假设模式。
此模式中的风速输出为空；它不是经过风修正的高度。

## NPZ 输入格式

加载使用 `allow_pickle=False`，所有字段应是普通数值或字符串数组。

### 预计算视差：retrieve

N 表示点数，C 表示相机数。

| 字段 | 形状 | 必需 |
|---|---|---|
| disparity_px | (N,C,2)，cross/along | 是 |
| correlations | (N,C) | 是 |
| zenith_deg | (C,2) 或 (N,C,2) | 是 |
| terrain_m | (C,) 或 (N,C) | 是 |
| time_offset_s | (C,) 或 (N,C) | 是 |
| latitude_deg | 标量或 (N,) | 是 |
| wind_direction_deg | 标量或 (N,) | 否；缺省零风 |
| pixel_size_m | 标量 | 否；默认 275 |
| reference_index | 标量整数 | 否；默认 4 |
| coordinate_system | 标量字符串 | 否；默认为 swath；视差输入的其他值拒绝 |
| height_datum | 标量字符串 | 否；默认为 ellipsoid，其他值拒绝 |

每个相机的地形和几何应取其实际匹配位置，不是都取参考影像坐标。

### 准备好的影像：images

| 字段 | 形状 | 必需 |
|---|---|---|
| images | (C,H,W)，一个选定波段 | 是 |
| plume_mask | (H,W)，只能为 0/1 | 是 |
| zenith_deg | (C,2) 或 (C,H,W,2) | 是 |
| terrain_m | (C,) 或 (C,H,W) | 是 |
| time_offset_s | (C,) | 是 |
| latitude_deg | 标量或 (H,W) | 是 |
| wind_direction_deg | 标量或 (H,W) | 否；缺省零风 |
| pixel_size_m、reference_index、coordinate_system、height_datum | 同上 | 否 |

所有相机影像必须已经具有一致的地形投影、方向、分辨率和像元对齐关系。
影像模式可使用 coordinate_system=SOM，但必须提供标量 image_to_swath_deg；
几何角度仍应在 swath 坐标中，程序会在匹配后旋转视差。默认旋转角为零。
视差模式仍仅接受 swath 输入。
真实场景建议使用逐像元几何；常量几何仅适用于几何近似合理的小区域。
v0.1 在匹配位置最近邻采样几何网格，尚未实现亚像元几何插值。

`--stride` 的规则是从图像原点开始，以给定步长在掩膜内采样。
`--search-radius ROWS COLS` 以参考像元为中心给出搜索半径。
未提供时，根据局部角度、最大高度和最大风速估计保守搜索范围；
这是局部近似，复杂地形或大范围裁剪需显式检查搜索范围。

## Python 接口

```python
import numpy as np
from minxpy import retrieve_points
from minxpy.examples import demo_bundle

bundle = demo_bundle()
results = retrieve_points(
    bundle["disparity_px"],
    bundle["correlations"],
    bundle["zenith_deg"],
    bundle["terrain_m"],
    bundle["time_offset_s"],
    bundle["latitude_deg"],
    wind_direction_deg=bundle["wind_direction_deg"],
)
for result in results:
    if result.valid:
        print(result.height_agl_m, result.wind_cross_ms, result.wind_along_ms)
```

## 质量筛选和诊断

默认最小高度为 250 m AGL，最大高度为 6000 m 椭球面以上，最大风速为 30 m/s，
相关阈值 0.65。参数保留原 MINX 默认量级，可用命令行修改。
`--relaxed` 把相关阈值设为 0.5，并放宽相机一致性阈值。
`--bidirectional-wind` 允许检索风向与给定输送方向反向。

quality_flag 是可组合的位标志：0 有效；1 相机不足；2 几何不稳定；
4 没有一致解；8 高度超范围；16 风速超范围；32 风向反向；64 输入无效。
零风结果另有 zero_wind_quality_flag，不能混用两种检索质量。

纯沿轨风向及方向斜率绝对值大于 15 的情况会返回几何质量标志，避免截断斜率改变风向。
其余近沿轨方向保留至少三相机要求；方向和视差误差仍会放大，详见压力审计。

`height_camera_spread_m` 是所选相机高度的样本标准差，
不是经过独立验证的置信区间。NPZ 保留相机成员、每相机高度、
视差、相关系数、图像匹配状态及输入几何，便于复查。

## 当前验证结果

2026-10-10：`pytest -q` 全部 **44 项通过**。

- 零风曲面几何与逐句译写的 IDL 标量交点公式一致，包含非零参考角度和起伏地形。
- 高度—风速采样值与原 IDL 标量公式一致。
- 独立平面几何输入验证多个风向的高度、风速、视差正负号和地形扣除。
- 测试整像元/亚像元匹配、辐射比例与偏置、缺测、无纹理、边缘峰和歧义峰。
- 完整测试“影像 → 匹配 → 风修正高度”、逐匹配位置几何采样、命令行和输出回读。
- 五个球面合成视差案例全部有效，高度重建最大偏差约 **2.59 m**。
- 三相机合成影像案例：已知 2200 m AGL、跨轨风速 5 m/s；
  实际输出约 2201.67 m AGL、5.002 m/s。

示例和真值保存在 `examples/demo_run/` 与 `examples/image_demo/`。
上述米级差异只反映理想合成数据的数值重建，不代表真实卫星测高精度。
原始 MINX/IDL 程序尚未在此环境运行，不能把标量公式对照称为全程序等价验证。

## 下一步接入真实 MISR

1. 获取至少一个同时有多相机 L1B2、地形/相机几何、时间信息和人工 MINX 输出的案例。
2. 实现具体产品版本的读取、填充值/量化值处理、投影及分辨率适配，保留真实角度和时间。
3. 将人工多边形或 DAR 转为烟羽掩膜，先对照同一区域、同一波段、相同相机集合。
4. 对照原 MINX 的逐相机视差、零风高度、风修正高度和有效检索覆盖率。
5. 再补两阶段匹配、地面配准纠正、DAR 兼容，以及自动烟羽识别。

许可与具体移植差异见 [NOTICE.md](NOTICE.md) 和 [LICENSE.txt](LICENSE.txt)。

## 真实 HDF4 案例适配

已下载九相机、几何与地形数据，并完成源点定位、质量解码、共同网格、
SOM 视差旋转和零风试算。详细结果见
[真实案例报告](../../results/validation_case_20170702/REPORT.md)。
HDF4 样例脚本位于 ../../scripts/，可用本机 jupyter_env 环境运行。
数据准备脚本当前针对路径 139、轨道 93285 的这个案例；不能直接用于所有轨道。
原版 MINX 逐点文件、人工烟羽边界和方向尚待定位，不能由当前试算推导真实误差。
