<div align="center">

# EdgePulse

**高性能工业边缘 / 轮廓匹配引擎（HALCON 语义兼容）**

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%2F%20FMA-f59e0b)](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows&logoColor=white)](#快速开始)
[![HALCON](https://img.shields.io/badge/HALCON-API%20Compatible-10b981)](#与-mvtec-halcon-算子对比)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*零外部依赖 · 单文件 ~1.28 MB 静态 C ABI 动态库 · 10MP–50MP 满背景大图全场景 < 20 ms 实时定位*

[核心能力](#核心能力) • [系统架构](#系统架构与核心原理) • [快速开始](#快速开始) • [对比 HALCON](#与-mvtec-halcon-算子对比) • [性能与精度](#性能与精度表现) • [C ABI 手册](#c-abi-接口与参数手册) • [目录结构](#目录结构)

</div>

---

## 简介

**EdgePulse** 是一个面向工业机器视觉定位场景的独立形状 / 轮廓匹配算子核心，使用 **C++17 + AVX2/FMA** 从零实现，以零外部依赖的 C ABI 动态库交付（导出产物为 `shapematch.dll` 与 `sm_*` 符号，便于直接接入现有 C++ / C# / Python 上位机）。

引擎在接口与打分语义上对齐 MVTec HALCON 的 `create_shape_model`、`create_shape_model_xld`、`find_shape_model`（含等比缩放与各向异性缩放），覆盖精密对位、Mark 点定位、密集多目标阵列、旋转/缩放定位、高反光跨极性工件以及 10MP–50MP 超高分辨率工业相机场景。

---

## 核心能力

- **全模态 2D 刚体与缩放匹配**：支持单尺度、等比缩放（`scale_min/max`）、各向异性缩放（`row_scale` / `col_scale`），支持 `USE_POLARITY`、`IGNORE_GLOBAL_POLARITY`、`IGNORE_LOCAL_POLARITY` 三种极性度量。
- **任意形状 ROI 与外部轮廓建模**：支持矩形 ROI、二值掩膜 ROI（`sm_create_model_with_mask`）以及外部 XLD/折线轮廓输入（`sm_create_model_from_contour`），可导出清理后的有序连续轮廓供上位机渲染。
- **10MP–50MP 大图毫秒级响应**：高分辨率层级采用 64×64 懒加载梯度瓦片 + 粗层积分图空区剪枝，跳过 93.75% 无关像素。
- **密集多目标与旋转包围盒 NMS**：支持 `num_matches = 0` 全量检出，采用精确旋转包围盒（Sutherland-Hodgman OBB）交并比抑制，紧密排列工件不互相误杀。
- **多相机线程安全与零依赖部署**：场景金字塔与 SAT 缓冲按调用/对象池隔离，支持多线程并发调用；静态链接运行时，无 OpenCV 或商业 Runtime 依赖，`shapematch.dll` 仅 ~1.28 MB。

---

## 系统架构与核心原理

### 总体流水线

```mermaid
flowchart TB
    classDef input fill:#eef6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef offline fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d
    classDef online fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12
    classDef fast fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef output fill:#f3f4f6,stroke:#374151,stroke-width:1.5px,color:#111827

    subgraph OFFLINE["离线建模 · Offline Model Creation"]
        direction LR
        TPL["灰度图 / 掩膜 / 外部轮廓<br/>sm_create_model*"]:::input
        STG["高斯降采样 + Sobel + Otsu<br/>Steger 双向链接 & TLS 重定位"]:::offline
        MDL["多层 SoA 模型金字塔<br/>+ 有序折线轮廓视图"]:::offline
        TPL --> STG --> MDL
    end

    subgraph ONLINE["在线定位 · Online Search (sm_find_model)"]
        direction TB
        subgraph S1["① 场景预处理与顶层粗搜"]
            direction LR
            IN["输入灰度图<br/>对象池缓冲复用"]:::input
            PYR["延迟金字塔 + SAT 积分图<br/>L0/L1 64×64 懒加载梯度瓦片"]:::online
            CS["16 列 int8 AVX2 粗搜<br/>PreRotI8 旋转缓存 + 贪心早停"]:::fast
            IN --> PYR --> CS
        end
        subgraph S2["② 逐层精修与亚像素输出"]
            direction LR
            POL["顶层局部 Polish + 2D NMS<br/>逐层并行追踪 (top-1 → L0)"]:::online
            GN["Strided Gauss-Newton 精修<br/>3×3 / 4×4 / 5×5 + OBB NMS"]:::fast
            OUT["SmMatch 位姿输出<br/>(0 命中自适应重试 / 跨极性兜底)"]:::output
            POL --> GN --> OUT
        end
        S1 --> S2
    end

    OFFLINE --> ONLINE
```

### 模块分层详解

#### 1. 离线建模层（`src/model.cpp`、`src/contour.cpp`）
- **图像与轮廓统一管线**：
  - 图像建模（`sm_create_model` / `sm_create_model_with_mask`）按模板尺寸自动推导 2–7 层图像金字塔，在各层计算平滑 Sobel 梯度、非极大值抑制（NMS）和 Otsu 自适应滞后阈值。
  - 外部轮廓建模（`sm_create_model_from_contour`）复用相同的清理与多层下采样管线，支持质心或包围盒中心（对齐 HALCON `create_shape_model_xld`）作为参考原点。
- **Steger 双向轮廓链接与去噪**：
  - 利用扁平数组链表空间网格加速邻域查询，依据欧氏距离、法向一致性与切线转角联合代价将离散边缘链接为连续折线。
  - 结合滑动窗口全最小二乘（TLS）直线重定位消除锯齿，并按 `min_size` 剔除孤立碎点。
- **双视图存储布局**：
  - **匹配视图**：采用 SoA（Structure-of-Arrays：`sx / sy / snx / sny`）连续存储，并以互质步长做空间打散，确保搜索阶段的贪心早停（Greediness）在前几个采样点就能覆盖轮廓全局。
  - **展示视图**：同步保留有序连续折线与 `contour_id`，可通过 `sm_get_model_contours` 导出供上位机直接绘制。

#### 2. 场景预处理、懒加载与并发执行层（`src/image.cpp`、`src/capi.cpp`）
- **场景对象池（`PooledSceneGuard`）**：连续节拍运行时复用场景金字塔与瓦片缓冲，消除每帧大内存分配与页错误抖动；各线程独立持有所属场景对象，保证多相机并发调用零竞态。
- **64×64 懒加载梯度瓦片**：占总像素 **93.75%** 的高分辨率层（`Level 0` / `Level 1`）在建塔阶段不整图计算 Sobel，仅当候选框在精修阶段真正落入某个 `64×64` 瓦片时才按需计算并缓存。这是 10MP–50MP 大图稳定在十几毫秒内的关键设计。
- **活跃梯度积分图（SAT）**：在顶层粗搜图上统计有效梯度像素前缀和，滑窗搜索时以 `O(1)` 代价跳过大面积纯色或无纹理背景区域。
- **常驻自旋线程池（`PersistentThreadPool`）**：工作线程在连续搜索阶段之间进行短时自旋（默认 `10000` 次 `_mm_pause`，空闲自动回退条件变量休眠），避免操作系统频繁线程唤醒延迟。

#### 3. 粗搜与 SIMD 加速层（`src/search.cpp`）
- **16 列 `int8` AVX2 粗搜内核**：
  - 将顶层场景单位梯度 `(ux, uy)` 拆分为奇偶列并量化至 `int8`，利用 `_mm256_maddubs_epi16` 单指令并发计算 16 个稀疏列的点积（访存带宽压缩为 `float32` 的 1/8）。
  - 配合 4 角度交错累加与贪心早停，覆盖单尺度、等比缩放、各向异性缩放、全局极性无关与极小模板（`Level 0/1`）全场景。
- **跨帧预旋转表缓存（`PreRotI8`）**：
  - 以 `(model.id, angle/scale 参数)` 为键缓存在 `thread_local` 中，连续帧匹配时直接复用已旋转量化的模板点表，避免重复三角计算与内存排布。
- **顶层二次精修（Polish）与逐层追踪**：
  - 粗搜候选经局部邻域 Polish（预计算角度三角表）与 2D NMS 去重后，从 `top-1` 逐层向 `Level 0` 并行细化位置、角度与尺度；单目标模式（`num_matches == 1`）在各层前自动剪除远低于榜首分数的弱候选。

#### 4. 亚像素精修、OBB NMS 与鲁棒性守卫（`src/search.cpp`、`src/model.cpp`）
- **直通 Strided Gauss-Newton 亚像素精修**：
  - 在 `Level 0` 梯度场上直接沿法向 1D 剖面求解 3×3（刚体）或 4×4/5×5（缩放）加权最小二乘正规方程，早期迭代抽点加速、末轮全量点收敛，按分块并行计算，0.5–1.2 ms 内即可收敛至亚像素精度。
- **精确旋转包围盒（OBB）NMS**：
  - 精修后的最终输出使用 Sutherland-Hodgman 多边形裁剪计算真实旋转矩形交并比，替代粗略外接圆半径抑制，避免高纵横比或紧密阵列工件互相误杀。
- **0 命中自适应兜底机制**：
  - **强模糊 / 高遮挡重试**：当首轮 0 命中时，自动适度放宽粗搜门限与 `greediness` 执行一次轻量复搜，最终仍严格按用户 `min_score` 验收，防止引入误报。
  - **跨帧极性翻转兜底**：当单尺度 `USE_POLARITY` 轮廓模型在 `< 8MP` 场景出现 0 命中时，自动切入 `IGNORE_LOCAL_POLARITY` 救援路径，结合底噪门限与连通分量结构守卫，兼顾高反光/反色召回与零误报。

---

## 快速开始

### 1. 环境要求与编译

- **平台**：Windows x64（CPU 需支持 **AVX2 + FMA**）
- **编译器**：MinGW-w64 `g++`（C++17，如 [w64devkit](https://github.com/skeeto/w64devkit) 或 MSYS2 MinGW64）

```powershell
# g++ 已在 PATH 中
powershell -ExecutionPolicy Bypass -File tools/build.ps1

# 或显式指定 MinGW bin 目录
$env:MINGW_BIN = "C:/w64devkit/bin"
powershell -ExecutionPolicy Bypass -File tools/build.ps1 -Target dll
```

编译产物位于 `dist/shapematch.dll`、`dist/libshapematch.a`、`tools/sm_probe.exe`（仓库 `dist/` 下已包含预编译 Windows x64 AVX2 二进制，可直接调用）。

### 2. C / C++ 调用示例

```cpp
#include "include/shapematch.h"
#include <cstdio>

void match_demo(const uint8_t* tpl, int tw, int th,
                const uint8_t* img, int iw, int ih) {
    SmCreateParams cp;
    sm_default_create_params(&cp);
    cp.metric = SM_METRIC_USE_POLARITY;

    void* model = nullptr;
    if (sm_create_model(tpl, tw, th, tw, -1, -1, -1, -1, &cp, &model) != SM_OK)
        return;

    SmFindParams fp;
    sm_default_find_params(&fp);
    fp.min_score   = 0.6;
    fp.num_matches = 1;
    fp.sub_pixel   = SM_SUBPIXEL_LEAST_SQUARES;

    SmMatch out[8];
    int32_t count = 0;
    if (sm_find_model(model, img, iw, ih, iw, &fp, out, 8, &count) == SM_OK) {
        for (int i = 0; i < count; ++i) {
            std::printf("#%d row=%.3f col=%.3f angle=%.4f rad score=%.4f\n",
                        i, out[i].row, out[i].column, out[i].angle, out[i].score);
        }
    }
    sm_free_model(model);
}
```

### 3. Python (`ctypes`) 与 C# (`P/Invoke`) 接入

- **Python**：使用 `ctypes.CDLL("dist/shapematch.dll")`，按 `include/shapematch.h` 声明 `SmCreateParams`、`SmFindParams`、`SmMatch` 结构体，直接传入 NumPy `uint8` 连续内存指针即可。
- **C#**：使用 `[DllImport("shapematch.dll", CallingConvention = CallingConvention.Cdecl)]` 搭配 `[StructLayout(LayoutKind.Sequential)]` 绑定 11 个导出函数；所有参数结构体均为纯标量 `int` / `double`，零封送拷贝开销。

### 4. 本地精度与性能验证

仓库内置了合成验证集与 7 组交错 A/B 性能对比脚本，可用于二次开发时防止性能或精度回归：

```powershell
# 运行精度门禁 + 1080p 速度验证
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify.ps1

# 相对指定 git commit 做 7 组交错 A/B 耗时对比
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ab_compare.ps1 -Ref HEAD -Runs 7
```

---

## 与 MVTec HALCON 算子对比

### 算子接口映射

| 能力维度 | **EdgePulse** (C ABI) | MVTec HALCON | 兼容性与说明 |
| :--- | :--- | :--- | :--- |
| **图像模板创建** | `sm_create_model` / `sm_create_model_with_mask` | `create_shape_model` | 支持矩形/任意掩膜 ROI、自动层数、Otsu 自适应对比度、Steger 轮廓清理 |
| **轮廓 / XLD 建模** | `sm_create_model_from_contour` | `create_shape_model_xld` | `contour_reference=1` 对齐 HALCON 包围盒中心参考点（验证偏差 **0.0013 px**） |
| **单尺度匹配** | `sm_find_model` (`scale_step=0`) | `find_shape_model` | 支持 `angle_start/extent`、`min_score`、`max_overlap`、`greediness` |
| **等比多尺度匹配** | `sm_find_model` (`scale_step>0`) | `find_scaled_shape_model` | 单一模型句柄统一处理，无需单独创建 scaled 模型 |
| **各向异性缩放匹配** | `sm_find_model` (`row/col_scale_step>0`) | `find_aniso_shape_model` | 支持行/列独立缩放搜索与 4×4/5×5 亚像素精修 |
| **极性模式 (`Metric`)** | `USE_POLARITY` / `IGNORE_GLOBAL_POLARITY` / `IGNORE_LOCAL_POLARITY` | `'use_polarity'` / `'ignore_global_polarity'` / `'ignore_local_polarity'` | 完整支持三种极性；轮廓模式额外提供 0 命中跨极性自动兜底与结构守卫 |
| **亚像素精修** | `NONE` / `INTERPOLATION` / `LEAST_SQUARES` | `'none'` / `'interpolation'` / `'least_squares'` | `LEAST_SQUARES` 采用直通 Strided Gauss-Newton |
| **模型轮廓导出** | `sm_get_model_contours` | `get_shape_model_contours` | 导出经 Steger 双向链接清理后的有序连续折线与 `contour_id` |
| **模型信息与步长** | `sm_get_model_info` / `sm_auto_angle_step` | `get_shape_model_params` | 暴露各层点数、自动对比度、参考点与半径推导步长 |
| **透视 / 局部变形** | 不支持 | `find_planar_uncalib_deformable_model` 等 | 本引擎专注刚体 + 等比/各向异性缩放 2D 定位 |

### 工程特性对比

| 对比项 | **EdgePulse** | MVTec HALCON |
| :--- | :--- | :--- |
| **授权与体积** | **MIT 开源**，单文件静态 DLL（~1.28 MB），零外部依赖 | 商业闭源授权 + 加密狗，整套 Runtime 百 MB 级 |
| **对比度换算** | 内部 Sobel 幅值门限，与 HALCON `sobel_amp` 换算比约 **×0.62**（传 `0` 均走自适应） | HALCON 内部梯度标度 |
| **10MP–50MP 大图** | Level 0 / Level 1 64×64 懒加载梯度瓦片 + SAT，50MP 中位 **14.7 ms** | 需配合上层手动裁剪 ROI 或降采样策略 |
| **同图同参速度** | `green-dot`（n=7 交错）：**3.55 ms** | `green-dot`（n=7 交错）：**4.05 ms**（EdgePulse 快 12%） |
| **硬件要求** | Windows x64（需 **AVX2 + FMA**） | x86/x64/ARM 及可选 GPU/OpenCL |

---

## 性能与精度表现

测试平台：Windows x64 · Intel Core i5-13500HX · MinGW-w64 `g++ -O2 -mavx2 -mfma -std=c++17`（详细基准记录见 [docs/benchmarks.md](docs/benchmarks.md)）。

### 1. 工业工位与超高分辨率大图

| 场景 | 图像规格 / 样本数 | 检出 / 拒识 | 典型精度 | 耗时 |
| :--- | :--- | :--- | :--- | ---: |
| **HALCON 24.11 同图对标 (`green-dot`)** | 同图同参 n=7 交错 | 全中 | 对齐 | **3.55 ms**（HALCON 4.05 ms） |
| **Mark / 轮廓定位** | 5 帧 / 9 帧 | 5/5 · 9/9 TP | 0.73–0.99 px / ≤0.09° | **1.6 – 4.6 ms** |
| **HALCON 19 实拍工程集** | 47 帧 | 12/12 TP · 3/3 TN | **0.29 px / 0.024°** | 中位 **7.3 ms** |
| **LED 跨帧极性翻转（含负样本）** | 55 帧 | 19/19 TP · 36/36 TN | 0.2–1.2 px / ≤0.8° | 均 **6.4 ms**（跨帧 12.2–16.0 ms） |
| **10MP 满背景杂乱大图** | 3840 × 2748（55 帧） | 48/50 TP · 0/5 FP | — | 中位 **5.1 ms**（max 7.5 ms） |
| **20MP 满背景杂乱大图** | 5472 × 3648（55 帧） | 49/50 TP · 0/5 FP | — | 中位 **7.4 ms**（max 10.0 ms） |
| **50MP 满背景杂乱大图** | 8192 × 6144（55 帧） | 49/50 TP · 0/5 FP | — | 中位 **14.7 ms**（max 17.7 ms） |

### 2. 公开工业视觉数据集与极端鲁棒性

以默认自动参数运行，零手工调参：

| 数据集 / 压测项 | 场景规格 | 检出 / 通过率 | 耗时 |
| :--- | :--- | :--- | ---: |
| **[DeepPCB](https://github.com/tangsanli5201/DeepPCB)** | 63 组真实 PCB 对位 / 22 组 360° 旋转 | **63/63 · 22/22 命中** | 中位 **2.21 / 2.31 ms** |
| **[Fastest_Image_Pattern_Matching](https://github.com/DennisLiu1993/Fastest_Image_Pattern_Matching)** | Pair 1–10 工业件（含 360° 旋转与 13MP 超密集阵列） | 全命中 · Pair 10 单帧 **106 目标** | **4.3 – 35.5 ms** |
| **[GeoMatchEnhance](https://github.com/AGengMingYan/GeoMatchEnhance)** | 80 帧全角 × 多尺度（0.7–1.3×） | **80/80 角度与尺度全中** | 中位 **14.26 ms**（max 17.27 ms） |
| **[shape_based_matching](https://github.com/meiqua/shape_based_matching)** | `case0`–`case2`（多尺度圆 / 旋转件 / 多目标） | 全部命中 | **2.2 – 9.3 ms** |
| **极端鲁棒性压测** | 离焦 `r=5.0` / 15% 对比度 / 55% 遮挡 / `σ=65` 噪声 / 5× 光照渐变 / 全图反色 | **全部通过**（误差 0.01–1.15 px） | **4.5 – 7.9 ms** |
| **跨场景硬负样本** | 2MP / 5MP / 12MP / 13MP 异图 | **5/5 零误报（0 FP）** | **7.5 – 39.6 ms** |

---

## C ABI 接口与参数手册

### 导出函数（11 个）

```c
void        sm_default_create_params(SmCreateParams* params);
void        sm_default_find_params(SmFindParams* params);

int32_t     sm_create_model(const uint8_t* pixels, int32_t width, int32_t height, int32_t stride,
                            int32_t roi_row1, int32_t roi_col1, int32_t roi_row2, int32_t roi_col2,
                            const SmCreateParams* params, void** out_model);

int32_t     sm_create_model_with_mask(const uint8_t* pixels, int32_t width, int32_t height, int32_t stride,
                                      const uint8_t* mask, int32_t mask_stride,
                                      int32_t roi_row1, int32_t roi_col1, int32_t roi_row2, int32_t roi_col2,
                                      const SmCreateParams* params, void** out_model);

int32_t     sm_create_model_from_contour(const SmContourPoint* points, int32_t count,
                                         int32_t num_levels, const SmCreateParams* params,
                                         void** out_model);

int32_t     sm_find_model(void* model, const uint8_t* pixels, int32_t width, int32_t height,
                          int32_t stride, const SmFindParams* params, SmMatch* out_matches,
                          int32_t max_matches, int32_t* out_count);

void        sm_free_model(void* model);
int32_t     sm_get_model_info(void* model, SmModelInfo* info);
int32_t     sm_get_model_contours(void* model, SmContourPoint* out_points, int32_t* out_contour_ids,
                                  int32_t max_points, int32_t* out_count);

double      sm_auto_angle_step(double max_radius);
const char* sm_version(void);
```

> **返回码 `SmStatus`**：`0 = SM_OK`，失败为负值（`-1 ARGUMENT` / `-2 IMAGE` / `-3 MODEL_TOO_SMALL` / `-4 NO_MEMORY` / `-5 LEVELS` / `-6 INTERNAL`）。

<details>
<summary><b>展开查看完整参数说明（SmCreateParams / SmFindParams / 环境变量）</b></summary>

#### 建模参数 `SmCreateParams`

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `num_levels` | `int32_t` | `0` | 金字塔层数，`0` 按模板尺寸自动推导（2–7 层） |
| `angle_start` / `angle_extent` | `double` | `-π` / `2π` | 建模起始角与角度跨度（弧度） |
| `angle_step_mode` | `int32_t` | `0` | `0 = SM_ANGLE_STEP_AUTO`，`1 = SM_ANGLE_STEP_VALUE` |
| `angle_step` | `double` | `0.0` | 显式角度步长（弧度，`angle_step_mode == 1` 时生效） |
| `optimization` | `int32_t` | `0` | 点数约简：`0=AUTO, 1=NONE, 2=LOW, 3=MEDIUM, 4=HIGH` |
| `metric` | `int32_t` | `0` | `0=USE_POLARITY`、`1=IGNORE_GLOBAL_POLARITY`、`2=IGNORE_LOCAL_POLARITY` |
| `contrast` | `double` | `0.0` | 滞后高阈值，`0` 为 Otsu 自适应（与 HALCON `sobel_amp` 换算比约 `×0.62`） |
| `min_contrast` | `double` | `0.0` | 滞后低阈值 / 场景有效梯度底噪门限，`0` 为自动 |
| `contour_reference` | `int32_t` | `0` | 轮廓模型参考点：`0` = 点质心，`1` = 包围盒中心（与 HALCON `create_shape_model_xld` 对齐） |

#### 查找参数 `SmFindParams`

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `angle_start` / `angle_extent` | `double` | `-π` / `2π` | 搜索角度范围（弧度） |
| `min_score` | `double` | `0.5` | 最终验收分数阈值（`0..1`，HALCON 兼容打分语义） |
| `num_matches` | `int32_t` | `1` | 最大返回目标数，`0` 表示返回全部 |
| `max_overlap` | `double` | `0.5` | 目标 OBB 重叠抑制比例（`0..1`） |
| `sub_pixel` | `int32_t` | `2` | `0=NONE`、`1=INTERPOLATION`、`2=LEAST_SQUARES`（推荐） |
| `num_levels` | `int32_t` | `0` | 搜索层数，`0` 使用模型全部层级 |
| `greediness` | `double` | `0.9` | 贪心早停系数（`0..1`） |
| `scale_min` / `scale_max` / `scale_step` | `double` | `1.0 / 1.0 / 0.0` | 等比缩放范围与步长；`scale_step == 0` 关闭缩放搜索 |
| `row_scale_*` / `col_scale_*` | `double` | `1.0 / 1.0 / 0.0` | 各向异性（行/列独立）缩放范围与步长；`step == 0` 关闭 |

#### 环境变量（运行期调优与诊断）

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `SM_THREADS` | CPU 逻辑核数 | 指定内部线程池并发线程数 |
| `SM_POOL_SPIN` | `10000` | 工作线程阶段间自旋 `_mm_pause` 次数 |
| `SM_MIN_CONTOUR_SIZE` | `4`（图像）/ `3`（轮廓） | Steger 连续轮廓最小点数，小于该值的孤立碎点将被剔除 |
| `SM_TIMING` | 未设置 | 设为 `1` 向 `stderr` 输出金字塔 / 粗搜 / 逐层 / 亚像素耗时分解 |
| `SM_FORCE_NN_PATCH` | `0` | 设为 `1` 强制启用局部 NN-DT 补丁预精修（用于对比排查） |

</details>

---

## 目录结构

```text
EdgePulse/
├── LICENSE                       # MIT 开源许可证
├── README.md                     # 项目架构、快速开始、性能与 C ABI 文档
├── docs/
│   └── benchmarks.md             # 公开数据集与鲁棒性压测历史明细
├── include/
│   ├── shapematch.h              # 稳定 C ABI 头文件（结构体与 11 个导出函数）
│   └── shapematch.def            # Windows DLL 显式导出表
├── src/
│   ├── capi.cpp                  # C ABI 封装、场景金字塔对象池、轮廓导出接口
│   ├── image.hpp / image.cpp     # AVX2 金字塔、懒加载 64×64 Sobel 瓦片、NMS/滞后边缘、常驻线程池
│   ├── contour.hpp / contour.cpp # Steger 双向轮廓链接与滑动窗口 TLS 重定位
│   ├── model.hpp / model.cpp     # 图像/轮廓建模、Otsu 自适应对比度、碎点剔除、局部 NN-DT
│   ├── search.hpp / search.cpp   # 16 列 int8 AVX2 粗搜、SAT 剪枝、逐层并行细化、GN 亚像素精修、OBB NMS
│   └── lsq_*.hpp / lsq_*.cpp     # 闭式正规方程精修模块
├── scripts/
│   ├── verify.ps1                # 精度门禁与 1080p 速度验证脚本
│   └── ab_compare.ps1            # 7 组交错 A/B 性能对比脚本
├── tests/
│   └── bench_harness.cpp         # 合成精度与性能评测程序
├── tools/
│   ├── build.ps1                 # 一键构建 DLL / 导入库 / 探针
│   ├── sm_probe.cpp              # 命令行最小化匹配与计时探针
│   └── roi_pipeline.hpp          # 探针依赖的 ROI 辅助头
└── dist/
    ├── shapematch.dll            # 预编译 Windows x64 AVX2 静态链接 DLL（零依赖）
    └── libshapematch.a           # MinGW 导入库
```

---

## 硬件要求与限制

- **指令集要求**：核心计算内核依赖 x86-64 **AVX2 + FMA** 指令集，暂不提供纯标量或非 AVX2 CPU 回退路径。
- **平台支持**：当前构建脚本面向 Windows x64（MinGW-w64）；核心源码采用标准 C++17 与 `<immintrin.h>`，可按需自行移植至 Linux x64。

---

## 参考文献与开源协议

- C. Steger, *"Occlusion, Clutter, and Illumination Invariant Object Recognition"*, ISPRS, 2002.
- C. Steger, *"An Unbiased Detector of Curvilinear Structures"*, IEEE TPAMI, 1998.
- M. Ulrich, C. Steger, A. Baumgartner, *"Real-Time Object Recognition Using a Modified Generalized Hough Transform"*, Pattern Recognition, 2003.

本项目基于 [MIT License](LICENSE) 开源。
