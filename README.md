# EdgePulse

> 高性能工业边缘 / 轮廓匹配引擎 — **C++17 · AVX2/FMA · Windows x64 C ABI · 零外部依赖 · HALCON 24.11 语义兼容**

**EdgePulse** 是一个面向工业机器视觉定位场景的独立形状/轮廓匹配引擎，以静态链接的 C ABI 动态库（为兼容现有上位机接入，导出产物沿用 `shapematch.dll` 与 `sm_*` C ABI）交付，可直接由 **C++ / C# (P/Invoke) / Python (ctypes)** 调用。接口参数与打分语义对齐 MVTec HALCON 24.11 的 `create_shape_model`、`create_shape_model_xld`、`find_shape_model`（含等比缩放与各向异性缩放变体）。

| 核心指标 | 实测表现（i5-13500HX · Windows x64） |
| :--- | :--- |
| **对标 HALCON 24.11** | `green-dot` 同图同参 **3.55 ms** vs HALCON **4.05 ms**（快 **12%**） |
| **工业实拍多工位** | CKV 4 工位 **35/35 TP · 16/16 TN（0 漏检 / 0 误报）**，`mark` 1.6–2.9 ms，`contour` 3.0–4.6 ms |
| **跨帧极性翻转** | CKV LED 55 帧专项 **19/19 TP · 36/36 TN**，均耗 **6.4 ms**，跨帧极性翻转 **12.2–16.0 ms** |
| **HALCON 19 工程集** | 47 帧中位 **7.3 ms** / P90 **19.8 ms** / 最大 **43.6 ms**（`known-transform` 精度 **0.29 px / 0.024°**） |
| **10MP / 20MP / 50MP 大图** | 满背景杂乱场景 150 正样本 + 15 负样本：中位 **5.1 / 7.4 / 14.7 ms**，全集最慢 **17.7 ms**（**0 帧超 50 ms**） |

---

## 目录

- [1. 系统架构与核心流水线](#1-系统架构与核心流水线)
- [2. 与 MVTec HALCON 算子全面对比](#2-与-mvtec-halcon-算子全面对比)
- [3. 关键性能优化设计](#3-关键性能优化设计)
- [4. 目录结构与源码职责](#4-目录结构与源码职责)
- [5. C ABI 接口与参数手册](#5-c-abi-接口与参数手册)
- [6. 完整实测基准](#6-完整实测基准)
- [7. 构建与快速接入](#7-构建与快速接入)

---

## 1. 系统架构与核心流水线

```mermaid
flowchart TB
    classDef input fill:#eef6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef offline fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d
    classDef online fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12
    classDef fast fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef output fill:#f3f4f6,stroke:#374151,stroke-width:1.5px,color:#111827

    subgraph OFFLINE["离线建模 · Offline Model Creation"]
        direction LR
        TPL["图像 / 轮廓输入<br/>sm_create_model(_from_contour)"]:::input
        STG["Sobel + Otsu + Steger 链接<br/>TLS 重定位 & 碎点剔除"]:::offline
        MDL["多层 SoA 模型金字塔<br/>+ sm_get_model_contours 导出"]:::offline
        TPL --> STG --> MDL
    end

    subgraph ONLINE["在线定位 · Online Search (sm_find_model)"]
        direction TB
        subgraph S1["① 场景预处理与粗搜"]
            direction LR
            IN["输入灰度图<br/>场景对象池复用"]:::input
            PYR["延迟金字塔 + SAT<br/>L0/L1 64x64 懒瓦片"]:::online
            CS["16 列 int8 AVX2 粗搜<br/>PreRotI8 缓存 + 早停"]:::fast
            IN --> PYR --> CS
        end
        subgraph S2["② 逐层细化与位姿输出"]
            direction LR
            REF["逐层并行细化 + NMS<br/>跳过 93.75% 无关像素"]:::online
            GN["Strided Gauss-Newton<br/>亚像素精修 (±0.29 px)"]:::fast
            OUT["SmMatch 位姿输出<br/>(0 命中自动跨极性兜底)"]:::output
            REF --> GN --> OUT
        end
        S1 --> S2
    end

    OFFLINE --> ONLINE
```

### 架构分层讲解

1. **离线建模层（`model.cpp` / `contour.cpp`）**
   - **双入口统一建模**：图像模板（`sm_create_model`）经多级下采样金字塔、融合平滑 Sobel 梯度、NMS 细化与 Otsu 自适应滞后阈值提取亚像素边缘；外部 XLD 轮廓（`sm_create_model_from_contour`）复用同一套清理与金字塔构建管线。
   - **Steger 双向轮廓链接与去噪**：依据邻点距离、法向一致性与切线转角的联合代价将离散边缘链接为连续折线，结合滑动窗口 TLS（全最小二乘）直线重定位与 `min_size` 碎点剔除，滤除孤立毛刺。
   - **双视图数据布局**：匹配侧采用 **SoA（Structure-of-Arrays，`sx/sy/snx/sny`）** 并以互质步长做空间打散，确保贪心早停尽早覆盖轮廓全局；展示侧同步保留有序连续折线，通过 `sm_get_model_contours` 供上位机直接渲染。

2. **场景预处理与懒加载层（`image.cpp` / `capi.cpp`）**
   - **内存对象池（`PooledSceneGuard`）**：在连续工业节拍中复用金字塔与瓦片缓冲区，避免每帧大块内存申请释放导致的延迟抖动。
   - **64×64 懒加载梯度瓦片**：占总像素 **93.75%** 的高分辨率层（`Level 0` / `Level 1`）不在建塔阶段整图计算 Sobel，仅在候选框真正触达的 `64×64` 瓦片内按需计算并缓存，是 10MP–50MP 大图控制在 15 ms 以内的核心基础。
   - **活跃梯度积分图（SAT）**：在顶层粗搜图上预计算有效梯度前缀和，滑动搜索时以 `O(1)` 代价跳过大面积纯色背景与低纹理区域。

3. **粗到细搜索与 SIMD 加速层（`search.cpp`）**
   - **16 列 `int8` AVX2 粗搜引擎**：将粗层单位梯度 `(ux, uy)` 拆分为奇偶列并量化至 `int8`，利用 `_mm256_maddubs_epi16` 单指令并发计算 16 个稀疏列的点积（访存带宽压缩至 `float32` 的 1/8），配合 4 角度交错累加与贪心早停。
   - **跨帧旋转表缓存（`PreRotI8`）**：按模型指针与搜索角度/尺度参数缓存在 `thread_local` 中，连续运行时第 2 帧起跳过重复旋转建表，建表耗时从 ~10 ms 降至 ~0.2 ms。
   - **逐层细化与 2D 并行**：粗搜候选先经过局部二次精修（Second Pass）与 NMS 去重，再从 `top-1` 逐层向 `Level 0` 追踪位置、角度及等比/各向异性缩放，通过常驻线程池实现 2D 细粒度并行。

4. **亚像素精修与跨极性守卫层（`search.cpp` / `model.cpp`）**
   - **直通 Strided Gauss-Newton**：在 `Level 0` 梯度场上直接求解 3×3（刚体）或 4×4/5×5（缩放）正规方程，早期迭代步长采样、末轮全量点精修，跳过耗时的局部距离变换（NN-DT），将亚像素收敛压缩至 **0.5–1.2 ms**；仅在小尺寸跨极性场景按需回退局部 NN-DT 补丁。
   - **0 命中跨极性自动兜底**：当单尺度 `USE_POLARITY` 轮廓模型在 `<8MP` 场景出现 0 命中（如 LED 跨帧反光或极性翻转）时，自动切入 `IGNORE_LOCAL_POLARITY` 救援路径，通过底噪门限（`mag >= 3.5`）抑制弱纹理杂波，并结合连通分量结构守卫与 GN-first 救援，保证零漏检与零误报。

---

## 2. 与 MVTec HALCON 算子全面对比

**EdgePulse** 在设计上直接对标 MVTec HALCON 24.11 的形状匹配算子族，力求在**接口语义可平滑替换**的前提下，通过现代 AVX2 SIMD、延迟瓦片与直通 Gauss-Newton 实现更低的延迟与零商业授权成本。

### 2.1 算子接口与功能映射

| 能力维度 | **EdgePulse** (C ABI) | MVTec HALCON 24.11 | 兼容性与差异说明 |
| :--- | :--- | :--- | :--- |
| **图像模板创建** | `sm_create_model` | `create_shape_model` | 语义一致；支持自动层数、Otsu 自动对比度、Steger 轮廓清理 |
| **轮廓 / XLD 建模** | `sm_create_model_from_contour` | `create_shape_model_xld` | `contour_reference=1` 对齐 HALCON 包围盒中心参考点（验证偏差 **0.0013 px**） |
| **单尺度匹配** | `sm_find_model` (`scale_step=0`) | `find_shape_model` | 支持 `angle_start/extent`、`min_score`、`max_overlap`、`greediness` |
| **等比多尺度匹配** | `sm_find_model` (`scale_step>0`) | `find_scaled_shape_model` | 单一入口统一处理，无需切换模型句柄或单独创建 scaled 模型 |
| **各向异性缩放匹配** | `sm_find_model` (`row/col_scale_step>0`) | `find_aniso_shape_model` | 支持行/列独立缩放搜索与 4×4/5×5 亚像素精修 |
| **极性模式 (`Metric`)** | `USE_POLARITY` / `IGNORE_GLOBAL_POLARITY` / `IGNORE_LOCAL_POLARITY` | `'use_polarity'` / `'ignore_global_polarity'` / `'ignore_local_polarity'` | 完整支持三种极性；轮廓模式额外提供 0 命中跨极性自动兜底与结构守卫 |
| **亚像素精修** | `NONE` / `INTERPOLATION` / `LEAST_SQUARES` | `'none'` / `'interpolation'` / `'least_squares'` | `LEAST_SQUARES` 采用直通 Strided Gauss-Newton，收敛快且精度与 HALCON 对齐 |
| **模型轮廓导出** | `sm_get_model_contours` | `get_shape_model_contours` | 导出经 Steger 双向链接清理后的有序连续折线与 `contour_id`，可直接渲染 |
| **模型信息与角度步长** | `sm_get_model_info` / `sm_auto_angle_step` | `get_shape_model_params` | 暴露各层点数、自动对比度、参考点与半径推导步长 |
| **透视 / 局部变形匹配** | 暂不支持 | `find_planar_uncalib_deformable_model` 等 | 本引擎专注刚体 + 等比/各向异性缩放 2D 定位 |

### 2.2 核心参数与工程特性对比

| 对比项 | **EdgePulse** | MVTec HALCON 24.11 |
| :--- | :--- | :--- |
| **部署形态与体积** | 单文件静态链接 `shapematch.dll`（**~1.27 MB**），零外部依赖 | 商业运行时（`halcon.dll` 等整套依赖，百 MB 级 + 加密狗/License） |
| **授权与可控性** | 全源码自主可控，支持针对特定工位/大图定制底层算子 | 闭源商业授权，按节点收费 |
| **对比度阈值换算** | `contrast` 为内部 Sobel 幅值门限，与 HALCON `sobel_amp` 换算比约 **×0.62**（传 `0` 均走自适应） | `Contrast` 对应 HALCON 内部幅度标度 |
| **10MP–50MP 大图策略** | Level 0 / Level 1 采用 **64×64 懒加载梯度瓦片 + SAT 剪枝**，跳过 93.75% 无关像素，50MP 中位 **14.7 ms** | 全图金字塔或需上层手动裁剪 ROI / 降采样配合 |
| **跨帧极性翻转（低对比度）** | 内置 `mag >= 3.5` 底噪过滤 + 连通性结构守卫，CKV LED 55 帧 **0 FP**、跨帧 **12.2–16.0 ms** | 需调优 `ignore_local_polarity` 与 `MinContrast` 防止杂乱背景误检 |
| **同图同参实测速度** | `green-dot`（n=7 交错）：**3.55 ms**（3.31–3.75 ms） | `green-dot`（n=7 交错）：**4.05 ms**（3.88–4.30 ms），**EdgePulse 快 12%** |
| **实测定位精度** | HALCON 19 工程集 `known-transform`：**0.29 px / 0.024°**（max 0.65 px / 0.054°）；XLD 参考点对齐偏差 **0.0013 px** | 亚像素级工业标杆（两者在常规场景处于同一精度量级） |
| **硬件要求** | Windows x64，CPU 需支持 **AVX2 + FMA** | 支持 x86/x64/ARM 及可选 GPU/OpenCL 加速 |

---

## 3. 关键性能优化设计

| 优化维度 | 核心机制 | 带来的收益 |
| :--- | :--- | :--- |
| **SIMD 向量化粗搜** | 将粗层场景单位梯度 `(ux, uy)` 拆分为奇偶列并量化至 `int8`，单条 32B AVX2 加载配合 `_mm256_maddubs_epi16` 同时计算 **16 个稀疏列** 的点积，叠加 4 角度交错累加与互质步长空间打散早停。 | 粗搜内存带宽降至 `float32` 的 **1/8**，常规场景粗搜压至 **1–3 ms**。 |
| **跨帧旋转表缓存** | `PreRotI8` 旋转坐标与法向查找表按模型指针与搜索参数缓存在 `thread_local` 中，跨帧直接复用。 | 连续采集从第 2 帧起，多尺度/大模板建表耗时从 ~10 ms 降至 **~0.2 ms**。 |
| **64×64 懒加载梯度瓦片** | 占总像素 **93.75%** 的 Level 0 / Level 1 不整图计算 Sobel，仅在候选框 ROI 命中的 `64×64` 瓦片上按需计算并缓存。 | 50MP 全画幅匹配中位耗时 **14.7 ms**，负样本 0 命中最慢仅 **13.2 ms**。 |
| **直通 Strided Gauss-Newton** | 常规模型跳过耗时的局部距离变换（NN-DT，原占 ~5 ms），早期迭代步长采样、末轮全量点精修，直接求解 3×3 / 4×4 正规方程。 | 亚像素精修耗时降至 **0.5–1.2 ms**，保持亚像素位置/角度精度。 |
| **Steger 轮廓链接与清理** | 建模板阶段执行双向切线轮廓链接（距离 + 法向 + 切线转角联合代价）与 `min_size` 碎点剔除，剔除孤立毛刺并支持 `sm_get_model_contours` 有序导出。 | 模板轮廓清晰连贯、减少背景误匹配，同时保留打散顺序供早停加速。 |
| **跨极性底噪抑制与结构守卫** | `IGNORE_LOCAL_POLARITY` 兜底路径在粗搜阶段滤除低幅值底噪（`mag < 3.5`），叠加连通分量结构覆盖守卫与 GN-first 救援。 | CKV LED 跨帧极性翻转从 ~40 ms 降至 **12.2–16.0 ms**，36 组压力负样本 **0 FP**。 |

---

## 4. 目录结构与源码职责

当前仓库仅包含纯算子源码、头文件、构建脚本、最小探针与预编译产物（共 28 个文件）：

```text
EdgePulse/
├── README.md                     # 架构说明、接口文档与实测基准
├── include/
│   ├── shapematch.h              # 稳定 C ABI 头文件（结构体与 10 个导出函数）
│   └── shapematch.def            # Windows DLL 显式导出表
├── src/
│   ├── capi.cpp                  # C ABI 封装、场景金字塔对象池、轮廓导出接口
│   ├── image.hpp / image.cpp     # AVX2 金字塔、懒加载 64x64 Sobel 瓦片、NMS/滞后边缘、线程池
│   ├── contour.hpp / contour.cpp # Steger 双向轮廓链接与滑动窗口 TLS 重定位
│   ├── model.hpp / model.cpp     # 图像/轮廓建模、Otsu 自适应对比度、碎点剔除、局部 NN-DT
│   ├── search.hpp / search.cpp   # 16 列 int8 AVX2 粗搜、SAT 剪枝、逐层并行细化、GN 亚像素精修
│   └── lsq_*.hpp / lsq_*.cpp     # 闭式正规方程精修链（可选诊断路径，默认关闭，共 10 个文件）
├── tools/
│   ├── build.ps1                 # 一键构建 DLL / 导入库 / 探针
│   ├── sm_probe.cpp              # 命令行最小化匹配与计时探针
│   └── roi_pipeline.hpp          # 探针依赖的 ROI 辅助头
└── dist/
    ├── shapematch.dll            # 预编译 Windows x64 AVX2 静态链接 DLL（零依赖）
    └── libshapematch.a           # MinGW 导入库
```

---

## 5. C ABI 接口与参数手册

### 5.1 导出函数一览（10 个）

```c
void        sm_default_create_params(SmCreateParams* params);
void        sm_default_find_params(SmFindParams* params);

int32_t     sm_create_model(const uint8_t* pixels, int32_t width, int32_t height, int32_t stride,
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

### 5.2 建模参数 `SmCreateParams`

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
| `contour_reference` | `int32_t` | `0` | 轮廓模型参考点：`0` = 点质心，`1` = 包围盒中心（与 HALCON `create_shape_model_xld` 严格对齐） |

### 5.3 查找参数 `SmFindParams`

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `angle_start` / `angle_extent` | `double` | `-π` / `2π` | 搜索角度范围（弧度） |
| `min_score` | `double` | `0.5` | 最终验收分数阈值（`0..1`，HALCON 兼容打分语义） |
| `num_matches` | `int32_t` | `1` | 最大返回目标数，`0` 表示返回全部 |
| `max_overlap` | `double` | `0.5` | 目标重叠抑制比例（`0..1`） |
| `sub_pixel` | `int32_t` | `2` | `0=NONE`、`1=INTERPOLATION`、`2=LEAST_SQUARES`（推荐） |
| `num_levels` | `int32_t` | `0` | 搜索层数，`0` 使用模型全部层级 |
| `greediness` | `double` | `0.9` | 贪心早停系数（`0..1`） |
| `scale_min` / `scale_max` / `scale_step` | `double` | `1.0 / 1.0 / 0.0` | 等比缩放范围与步长；`scale_step == 0` 关闭缩放搜索 |
| `row_scale_*` / `col_scale_*` | `double` | `1.0 / 1.0 / 0.0` | 各向异性（行/列独立）缩放范围与步长；`step == 0` 关闭 |

### 5.4 环境变量（运行期调优与诊断）

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `SM_THREADS` | CPU 逻辑核数 | 指定内部线程池并发线程数 |
| `SM_MIN_CONTOUR_SIZE` | `4`（图像）/ `3`（轮廓） | Steger 连续轮廓最小点数，小于该值的孤立碎点将被剔除 |
| `SM_TIMING` | 未设置 | 设为 `1` 向 `stderr` 输出金字塔 / 粗搜 / 逐层 / 亚像素详细耗时分解 |
| `SM_FORCE_NN_PATCH` | `0` | 设为 `1` 强制启用旧版 NN-DT 补丁预精修（仅用于对比排查） |

---

## 6. 完整实测基准

测试平台：Windows x64 · Intel Core i5-13500HX · MinGW-w64 `g++ -O2 -mavx2 -mfma -std=c++17`。

### 6.1 同图同参对标 MVTec HALCON 24.11（交错采样）

| 测试对 | **EdgePulse** | HALCON 24.11 | 耗时比 (ours / HALCON) | 结论 |
| :--- | ---: | ---: | ---: | :--- |
| `green-dot / green-dots` (`min_score=0.5`, n=7) | **3.55 ms** (3.31–3.75) | **4.05 ms** (3.88–4.30) | **0.88×** | **快于 HALCON 12%** |

### 6.2 工业实拍多工位与复杂工况

| 基准集 | 样本数 | 命中 / 拒识 | 位置 / 角度误差 | 耗时分布 |
| :--- | ---: | :--- | :--- | :--- |
| **CKV 4 工位（Studio 基准）** | 51 帧 | **35/35 TP · 16/16 TN**（0 FN / 0 FP）<br>`mark` 5/5 · `contour` 9/9 · `magnetic` 13/13 · `led` 8/8 | `rendered_pose`: 0.99 px / 0.036°<br>`training_photo`: 0.73 px / 0.089° | `mark`: **1.6–2.9 ms**<br>`contour`: **3.0–4.6 ms**<br>`magnetic` (0.5–2.0×): **16–24 ms** |
| **CKV LED 55-case 专项**<br>（跨帧极性翻转 + 36 组压力负样本） | 55 帧 | **19/19 TP**（8/8 实拍 + 11/11 构造）<br>**36/36 TN（0 FP）** | 构造图 0.2–1.2 px / ≤ 0.8° | 全集均耗 **6.4 ms**<br>首帧 **4.1 ms** · 构造图 **1.1–1.6 ms**<br>跨帧极性翻转 **12.2–16.0 ms** |
| **HALCON 19 工程实拍集** | 47 帧 | `known-transform`: **12/12 TP**<br>`blank-negative`: **3/3 TN**<br>`physical-cross-frame`: **22/32 有候选** | 平均 **0.29 px**（max 0.65 px）<br>平均 **0.024°**（max 0.054°） | 中位 **7.3 ms** · P90 **19.8 ms**<br>最慢 **43.6 ms**（**0 帧超 50 ms**） |

### 6.3 10MP / 20MP / 50MP 满背景杂乱工业大图（150 正样本 + 15 负样本）

5 种真实工业模板（`screws` / `bga` / `pchip` / `cplate` / `pcb`）嵌入实拍纹理满背景全画幅，每场景 10 帧（360° 旋转平移 + 暗光 + 离焦模糊）+ 1 帧满背景 0 命中负样本：

| 分辨率 | 图像尺寸 | TP / 50 | 负样本 FP | 中位耗时 | P90 耗时 | 最慢正样本 | 最慢负样本 | 超 50 ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10MP** | 3840 × 2748 | **48/50** | **0/5** | **5.1 ms** | **6.5 ms** | **7.5 ms** | **4.0 ms** | **0 / 50** |
| **20MP** | 5472 × 3648 | **49/50** | **0/5** | **7.4 ms** | **9.1 ms** | **10.0 ms** | **5.0 ms** | **0 / 50** |
| **50MP** | 8192 × 6144 | **49/50** | **0/5** | **14.7 ms** | **16.9 ms** | **17.7 ms** | **13.2 ms** | **0 / 50** |
| **轮廓模板 10–50MP** | `sm_create_model_from_contour` | — | — | **5.6–15.0 ms** | — | **17.3 ms** | **23.4 ms** | **0** |

---

## 7. 构建与快速接入

### 7.1 编译（Windows MinGW-w64）

```powershell
# 同时构建 dist/shapematch.dll、dist/libshapematch.a 与 tools/sm_probe.exe
powershell -ExecutionPolicy Bypass -File tools/build.ps1

# 仅构建 DLL
powershell -ExecutionPolicy Bypass -File tools/build.ps1 -Target dll
```

> 编译器要求支持 AVX2 + FMA 与 C++17（默认编译参数：`-O2 -mavx2 -mfma -std=c++17 -funroll-loops -DNDEBUG -fno-math-errno -static`）。

### 7.2 C / C++ 最小调用示例

```cpp
#include "include/shapematch.h"
#include <cstdio>

void run_example(const uint8_t* tpl_img, int tw, int th,
                 const uint8_t* scene_img, int sw, int sh) {
    SmCreateParams cp;
    sm_default_create_params(&cp);
    cp.metric = SM_METRIC_USE_POLARITY;

    void* model = nullptr;
    if (sm_create_model(tpl_img, tw, th, tw, -1, -1, -1, -1, &cp, &model) != SM_OK)
        return;

    // 可选：导出清理后的连续轮廓供 UI 绘制
    int32_t n_pts = 0;
    sm_get_model_contours(model, nullptr, nullptr, 0, &n_pts);

    SmFindParams fp;
    sm_default_find_params(&fp);
    fp.min_score   = 0.6;
    fp.num_matches = 1;
    fp.sub_pixel   = SM_SUBPIXEL_LEAST_SQUARES;

    SmMatch matches[8];
    int32_t found = 0;
    if (sm_find_model(model, scene_img, sw, sh, sw, &fp, matches, 8, &found) == SM_OK) {
        for (int i = 0; i < found; ++i) {
            std::printf("#%d row=%.3f col=%.3f angle=%.4f rad score=%.4f
",
                        i, matches[i].row, matches[i].column,
                        matches[i].angle, matches[i].score);
        }
    }
    sm_free_model(model);
}
```

### 7.3 C# P/Invoke 绑定要点

使用 `[DllImport("shapematch.dll", CallingConvention = CallingConvention.Cdecl)]` 声明 `include/shapematch.h` 中的 10 个导出函数，结构体使用 `[StructLayout(LayoutKind.Sequential)]` 按 C 字段顺序对齐（注意 `SmCreateParams`、`SmFindParams`、`SmMatch` 均为纯标量 `int` / `double`，无托管对象封送开销）。
