# shapematch — 高性能工业形状/轮廓匹配算子核心（HALCON 24.11 兼容）

`shapematch` 是一个使用现代 C++20 + AVX2/FMA 指令集实现的工业视觉形状/轮廓匹配引擎，面向 **Windows x64 C ABI DLL**（静态链接 MinGW 运行时，零外部依赖，可直接被 C# / C++ / Python 调用），接口语义与 MVTec HALCON 24.11 的 `create_shape_model` / `create_shape_model_xld` / `find_shape_model`（含 `scaled`、`aniso` 变体）保持兼容。

在保持零误报与亚像素级精度的前提下，已在常规工业图（`green-dot` **3.55 ms** vs HALCON **4.05 ms**，快 **12%**）、跨帧极性翻转（CKV LED **12–16 ms**，55 帧全集均耗 **6.4 ms**）、47 帧 HALCON 实拍集（中位 **7.3 ms** / P90 **19.8 ms** / 最大 **43.6 ms**）以及 **10MP / 20MP / 50MP 满背景杂乱大图**（中位 **5.1 / 7.4 / 14.7 ms**，全集 150 帧最慢 **17.7 ms**）上实现全场景 **< 50 ms** 实时识别。

---

## 1. 系统架构

```mermaid
flowchart TB
    subgraph Build["模板构建阶段 (Offline Model Creation)"]
        I1["图像模板 sm_create_model"] --> P1["图像金字塔 + 延迟 Sobel 梯度"]
        P1 --> E1["NMS + 滞后阈值 + 亚像素边缘"]
        E1 --> C1["Steger 双向轮廓链接 + min_size 碎点剔除"]
        I2["轮廓模板 sm_create_model_from_contour"] --> C1
        C1 --> M1["多层级 SoA 模型金字塔<br/>(sx/sy/snx/sny + fast_level0 + export_contours)"]
    end

    subgraph Search["在线匹配阶段 (Online Search)"]
        S0["输入灰度图"] --> SP["场景金字塔 + 64×64 懒加载梯度瓦片 (Lazy Tiles)"]
        SP --> SAT["粗层活跃梯度积分图 (SAT) 剪枝"]
        SAT --> CS["16 列 int8 AVX2 (_mm256_maddubs_epi16) 粗搜<br/>4 角度交错 + 跨帧 PreRotI8 缓存 + 贪心早停"]
        CS --> POL["粗层局部精修 (Second Pass) + NMS 抑制"]
        POL --> LV["金字塔逐层细化 (top-1 → Level 0)<br/>2D 细粒度多线程并行 + fast_level0"]
        LV --> GN["亚像素精修: 直通 Strided Gauss-Newton (3×3 / 4×4)<br/>(小尺寸跨极性模型按需回退局部 NN-DT 补丁)"]
        GN --> FB{"0 命中且为单尺度<br/>USE_POLARITY 轮廓?"}
        FB -- "否" --> OUT["输出 SmMatch (row, col, angle, score, scale)"]
        FB -- "是 (<8MP)" --> LP["IGNORE_LOCAL_POLARITY 兜底<br/>底噪抑制(mag≥3.5) + 结构连通性守卫 + GN-first 救援"]
        LP --> OUT
    end

    M1 --> CS
```

### 核心模块与源码结构

| 路径 | 职责说明 |
|---|---|
| `include/shapematch.h` | 稳定 C ABI 头文件：结构体（`SmCreateParams`、`SmFindParams`、`SmMatch`、`SmModelInfo`、`SmContourPoint`）与 10 个导出函数声明 |
| `include/shapematch.def` | Windows DLL 显式导出表（防止 MinGW 隐式导出遗漏符号） |
| `src/capi.cpp` | C ABI 封装、场景金字塔对象池（`PooledSceneGuard`）、模型信息及连续轮廓导出（`sm_get_model_contours`） |
| `src/image.cpp` / `image.hpp` | AVX2 下采样金字塔、融合平滑+Sobel 梯度、按需 64×64 瓦片计算、NMS 与滞后阈值亚像素边缘提取、线程池（`parallel_for`） |
| `src/contour.cpp` / `contour.hpp` | **Steger 双向切线轮廓链接**（距离 + 法向 + 切线转角联合代价）与滑动窗口 TLS 直线重定位 |
| `src/model.cpp` / `model.hpp` | 图像/轮廓建模、Otsu 自适应对比度、`min_size` 碎点清理、连通分量恢复（结构守卫用）、延迟场景金字塔与局部 NN-DT 补丁 |
| `src/search.cpp` / `search.hpp` | 16 列 `int8` AVX2 粗搜（含跨帧 `PreRotI8` 缓存与互质步长空间打散）、SAT 空区剪枝、逐层并行细化、直通 Strided Gauss-Newton 亚像素精修、HALCON 兼容打分准则与轮廓跨极性兜底 |
| `src/lsq_*.cpp` | 实验性闭式正规方程亚像素精修链（离线验证用，默认关闭） |
| `tools/build.ps1` | 一键编译 `dist/shapematch.dll`、`dist/libshapematch.a`、`tools/sm_probe.exe` |
| `tools/sm_probe.cpp` / `roi_pipeline.hpp` | 命令行最小化测试与耗时探针（可直接加载灰度图验证） |

### 关键架构优化亮点
1. **16 列 `int8` AVX2 粗搜内核**：将场景单位梯度 `(ux, uy)` 拆分为奇偶列并量化至 `int8`，单条 32B 加载指令即可用 `_mm256_maddubs_epi16` 同时计算 16 个稀疏列的点积（内存带宽降至 `float32` 的 1/8），配合 4 角度交错累加与贪心早停。
2. **跨帧 `PreRotI8` 缓存**：多尺度/单尺度旋转表按模型指针与搜索参数缓存于 `thread_local`，连续运行时第 2 帧起建表耗时从 ~10 ms 降至 **0.2 ms**。
3. **64×64 懒加载梯度瓦片（Lazy Tiles）**：Level 0 / Level 1（占金字塔 93.75% 像素）在 10MP/20MP/50MP 大图上不整图计算 Sobel，仅在候选框 ROI 内按需计算。
4. **直通 Strided Gauss-Newton 亚像素精修**：跳过常规单/多尺度模型冗余的局部距离变换（NN-DT，原占 ~5 ms），早期迭代步长采样、末轮全量点精修，将亚像素耗时压至 **0.5–1.2 ms**。
5. **Steger 双向轮廓链接 + `min_size` 碎点剔除**：清理孤立噪点毛刺，同时保留空间打散顺序供匹配早停使用，并通过 `sm_get_model_contours` 导出有序连续折线供上位机渲染。

---

## 2. 接口与参数说明

### 导出函数（C ABI）

```c
void    sm_default_create_params(SmCreateParams* params);
void    sm_default_find_params(SmFindParams* params);
int32_t sm_create_model(const uint8_t* pixels, int32_t width, int32_t height, int32_t stride,
                        int32_t roi_row1, int32_t roi_col1, int32_t roi_row2, int32_t roi_col2,
                        const SmCreateParams* params, void** out_model);
int32_t sm_create_model_from_contour(const SmContourPoint* points, int32_t count,
                                     int32_t num_levels, const SmCreateParams* params,
                                     void** out_model);
int32_t sm_find_model(void* model, const uint8_t* pixels, int32_t width, int32_t height,
                      int32_t stride, const SmFindParams* params, SmMatch* out_matches,
                      int32_t max_matches, int32_t* out_count);
void    sm_free_model(void* model);
int32_t sm_get_model_info(void* model, SmModelInfo* info);
int32_t sm_get_model_contours(void* model, SmContourPoint* out_points, int32_t* out_contour_ids,
                              int32_t max_points, int32_t* out_count);
double  sm_auto_angle_step(double max_radius);
const char* sm_version(void);
```

### 建模参数 `SmCreateParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `num_levels` | `int32_t` | `0` | 金字塔层数，`0` 为自动推导（按模板尺寸自动决定 2–7 层） |
| `angle_start` | `double` | `-π` | 建模起始角（弧度） |
| `angle_extent` | `double` | `2π` | 建模角度跨度（弧度） |
| `angle_step_mode` | `int32_t` | `0` | `0 = SM_ANGLE_STEP_AUTO`（按最大半径自动推导），`1 = SM_ANGLE_STEP_VALUE` |
| `angle_step` | `double` | `0.0` | 显式角度步长（弧度，当 `angle_step_mode == 1` 时生效） |
| `optimization` | `int32_t` | `0` | 点数约简策略：`0=AUTO, 1=NONE, 2=LOW, 3=MEDIUM, 4=HIGH` |
| `metric` | `int32_t` | `0` | 极性模式：`0=USE_POLARITY`、`1=IGNORE_GLOBAL_POLARITY`、`2=IGNORE_LOCAL_POLARITY` |
| `contrast` | `double` | `0.0` | 滞后高阈值，`0` 为 Otsu 自适应（注：与 HALCON `sobel_amp` 换算比约 `×0.62`） |
| `min_contrast` | `double` | `0.0` | 滞后低阈值 / 场景有效梯度底噪门限，`0` 为自动 |
| `contour_reference` | `int32_t` | `0` | 轮廓模型参考点：`0` = 点质心，`1` = 包围盒中心（与 HALCON `create_shape_model_xld` 对齐） |

### 查找参数 `SmFindParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `angle_start` / `angle_extent` | `double` | `-π` / `2π` | 搜索角度范围（弧度） |
| `min_score` | `double` | `0.5` | 最终验收分数阈值（`0..1`，HALCON 语义准则） |
| `num_matches` | `int32_t` | `1` | 最大返回目标数，`0` 为返回全部 |
| `max_overlap` | `double` | `0.5` | 目标重叠抑制比例（`0..1`） |
| `sub_pixel` | `int32_t` | `2` | 亚像素模式：`0=NONE, 1=INTERPOLATION, 2=LEAST_SQUARES`（推荐） |
| `num_levels` | `int32_t` | `0` | 搜索层数，`0` 使用模型全部层 |
| `greediness` | `double` | `0.9` | 贪心早停系数（`0..1`） |
| `scale_min` / `scale_max` / `scale_step` | `double` | `1.0 / 1.0 / 0.0` | 等比缩放范围与步长；`scale_step == 0` 关闭缩放搜索 |
| `row_scale_*` / `col_scale_*` | `double` | `1.0 / 1.0 / 0.0` | 各向异性（行/列独立）缩放范围与步长；`step == 0` 关闭 |

### 常用环境变量（调优与诊断）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `SM_THREADS` | CPU 逻辑核数 | 指定内部线程池并发线程数 |
| `SM_MIN_CONTOUR_SIZE` | `4`（图像）/ `3`（轮廓） | Steger 连贯轮廓最小点数，剔除小于该值的孤立碎点 |
| `SM_TIMING` | 未设置 | 设为 `1` 时向 `stderr` 打印金字塔 / 粗搜 / 逐层 / 亚像素详细耗时分解 |
| `SM_FORCE_NN_PATCH` | `0` | 设为 `1` 强制走旧版 NN-DT 补丁亚像素预精修（用于对比排查） |

---

## 3. 实测结果总览

以下所有结果均在同一台 Windows x64 主机（Intel Core i5-13500HX）实测验证（提交 `87dd6c4`）。

### 3.1 同图同参数对标 MVTec HALCON 24.11（交错测试，消除漂移）

| 测试对 | `shapematch` (ours) | HALCON 24.11 | 速度比 (ours / HALCON) | 结论 |
|---|---:|---:|---:|---|
| `green-dot / green-dots` (`min_score=0.5`, n=7) | **3.55 ms**（min 3.31 / max 3.75） | **4.05 ms**（min 3.88 / max 4.30） | **0.88×** | **快于 HALCON 12%** |

### 3.2 工业实拍与多工位精度/耗时验收（零漏检、零误报）

| 基准测试集 | 样本规模 | 命中 / 拒识 | 位置 / 角度误差 | 耗时分布 |
|---|---:|---|---|---|
| **CKV 4 工位（98-case Studio 基准）** | 51 帧 | **35/35 TP, 16/16 TN（0 FN, 0 FP）**<br>`mark` 5/5、`contour` 9/9、`magnetic` 13/13、`led` 8/8 | `rendered_pose`: 0.99 px / 0.036°<br>`training_photo`: 0.73 px / 0.089° | `mark`: **1.6–2.9 ms**<br>`contour`: **3.0–4.6 ms**<br>`magnetic` (0.5–2.0×): **16–24 ms** |
| **CKV LED 55-case 专项**（含跨帧极性翻转 & 36 组压力负样本） | 55 帧 | **19/19 TP**（8/8 实拍 + 11/11 构造）<br>**36/36 TN（0 FP）** | 构造图 0.2–1.2 px / ≤0.8° | 全集平均 **6.4 ms**<br>首帧 **4.1 ms** / 构造图 **1.1–1.6 ms**<br>跨帧极性翻转 **12.2–16.0 ms** |
| **HALCON 19 工程实拍集（47 帧）** | 47 帧 | `known-transform`: **12/12 TP**<br>`blank-negative`: **3/3 TN**<br>`physical-cross-frame`: **22/32 有候选** | 平均 **0.29 px**（max 0.65 px）<br>平均 **0.024°**（max 0.054°） | 中位 **7.3 ms** / P90 **19.8 ms** / 最慢 **43.6 ms**<br>**0 帧超 50 ms** |

### 3.3 10MP / 20MP / 50MP 满背景杂乱工业大图实测（150 正样本 + 15 负样本）

使用 5 种真实工业模板（`screws` / `bga` / `pchip` / `cplate` / `pcb`）嵌入真实工业实拍图平铺的满背景全画幅中，每场景 10 帧（8 组 360° 旋转平移 + 暗光 + 离焦模糊）+ 1 帧满背景 0 命中负样本：

| 分辨率 | 图像像素 | TP / 50 | 负样本 FP | 中位耗时 | P90 耗时 | 最慢正样本 | 最慢负样本 | 超 50 ms 帧数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **10MP** | 3840 × 2748 | **48/50** | **0/5** | **5.1 ms** | **6.5 ms** | **7.5 ms** | **4.0 ms** | **0 / 50** |
| **20MP** | 5472 × 3648 | **49/50** | **0/5** | **7.4 ms** | **9.1 ms** | **10.0 ms** | **5.0 ms** | **0 / 50** |
| **50MP** | 8192 × 6144 | **49/50** | **0/5** | **14.7 ms** | **16.9 ms** | **17.7 ms** | **13.2 ms** | **0 / 50** |
| **轮廓模板 10/20/50MP** | `sm_create_model_from_contour` | — | — | **5.6–15.0 ms** | — | **17.3 ms** | **23.4 ms** | **0** |

---

## 4. 构建与快速使用

### Windows MinGW-w64 构建

```powershell
powershell -ExecutionPolicy Bypass -File tools/build.ps1
```

产物输出：
- `dist/shapematch.dll`（Windows x64 AVX2，静态链接，可直接部署）
- `dist/libshapematch.a`（MinGW 导入库）
- `tools/sm_probe.exe`（命令行测试与计时探针）

### C / C# 调用方式

C/C++ 直接 `#include "include/shapematch.h"` 并链接 `dist/libshapematch.a`；C# 通过 `DllImport("shapematch.dll", CallingConvention = CallingConvention.Cdecl)` 按 `include/shapematch.h` 中的结构体布局与 10 个导出函数声明绑定即可。
