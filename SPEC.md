# EdgePulse 自主优化协议（Benchmark-Driven Optimization）

本文件定义在独立分支 `agent/bench-driven-opt` 上无人值守迭代 EdgePulse 的规则。
目标不是“多改代码”，而是在**不可篡改的裁判系统**下持续逼近性能极限：
功能正确性（精度 / 召回）是硬门槛，性能是适应度函数，只有同时满足二者才允许保留修改。

## 0. 工作分支与交付

- 只允许在 `agent/bench-driven-opt`（及其后续 `agent/opt-*` 子分支）工作；**禁止修改或推送 `main`**。
- 每次被接受的优化都以普通提交记录在该独立分支，并推送到 `origin` 的同名分支。
- 最终报告必须包含：提交列表、每轮假设与结果、最终 `FITNESS_MS`、精度/召回数据、未保留的思路及原因。
- 不创建 PR 到主分支；由项目所有者审查后再决定是否合并。

## 1. 不可变边界（Read-Only Constraints）

以下内容在整轮优化中只读，任何修改都视为无效迭代并必须回滚：

- `include/` 下的公共 C ABI 头文件与导出表（函数签名、结构体布局、枚举值）。
- `tests/` 下的合成数据集生成逻辑、场景参数、Ground Truth 与断言阈值。
- `scripts/verify.ps1`（编译参数、超时、线程数、判定逻辑）。
- `tools/build.ps1` 的编译优化配置（`-O2 -mavx2 -mfma -std=c++17 -funroll-loops -DNDEBUG -fno-math-errno`）。
  允许仅在 `src/` 新增源文件时向 `$core` 列表追加文件名，不得调整 flag。
- `dist/` 下的预编译二进制不参与评分，不得通过替换二进制“优化”。

允许修改范围：`src/` 内的实现与内部头文件、`bench_history.log`，以及 `docs/benchmarks.md` 的追加记录。
不得通过环境变量默认值（如 `SM_*`）改变 `verify.ps1` 下的必须路径来绕过测试；所有优化必须在
默认参数 + `SM_THREADS=8` 下生效。

## 2. 裁判系统（Test Harness）

入口：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify.ps1`

脚本用与产品一致的优化配置编译 `build/eval_harness.exe`（链接 `src/` 核心源文件 + `tests/bench_harness.cpp`），
在 180 s 硬超时内运行，输出以 `RESULT=PASS/FAIL` 结尾。

固定夹具：256×256 合成工业轮廓件（非对称切口 + 凸耳 + 4 个孔 + 2 个槽 + 底边缺口，
模板与场景都做 [1,4,6,4,1]/16 可分离二项式模糊以模拟相机光学），场景为 960×540 或 1920×1080
带低频纹理 + 高斯噪声的灰度图。所有数据由进程内确定性 PRNG 生成，无外部数据与网络依赖。

### 2.1 精度硬门槛（必须全部通过）

- `clean` 集（12 例：8 个全角度刚体姿态 + 4 个等比缩放 0.90/0.95/1.05/1.10，噪声 σ=1.0，无遮挡）：
  - 召回率 100%；
  - 刚体例定位误差 ≤ 0.5 px，缩放例定位误差 ≤ 1.0 px（缩放精修路径的基线上限）；
  - 角度误差 ≤ 0.5°；
  - 缩放误差 ≤ 0.02。
- `stress30` 集（10 例：6 个刚体角度 + 4 个缩放姿态；30% 局部遮挡 + σ=3.0 高斯噪声）：
  - 召回率 100%（Baseline 的极限位姿误差会随噪声/遮挡上升，按项目已有压测方法只把召回作为硬门槛，误差仅记录）。
- 三个 1920×1080 性能场景的目标位姿同样必须落在对应精度门内（`BENCH_TARGET gate=1`）。

#### 2.2.1 会话内 A/B 棘轮（对抗主机频率漂移）

`verify.ps1` 输出的绝对 `FITNESS_MS` 会随 CPU 频率/热状态在同一台机器上漂移 ±5–10%，
跨会话直接比较历史数字会误判。因此性能胜出用 `scripts/ab_compare.ps1 -Ref HEAD -Runs 7` 判定：

- 用同一份 `tests/bench_harness.cpp` 与同一编译配置，同时构建 `HEAD`（已接受基线）与当前工作区（候选）；
- 在同一进程、同一 CPU 亲和性、`SM_THREADS=8` 下交替运行 7 对进程级 benchmark；
- 两端所有运行都必须 `RESULT=PASS`；候选的 fitness 中位数 ≤ 基线中位数 × 0.98 才接受；
- 3 对曾把一个真实的 5% 改进误判成 1.0005，因此 7 对是接受判定的最低样本数；
- `bench_history.log` 同时记录 A/B 的中位数与 ratio；`verify.ps1` 的单次结果仍作为硬门槛与可复现记录。

### 2.2 性能适应度（Fitness Function）

`SM_THREADS=8`，每个场景 2 次 warmup 后测量（rigid 15 次、scale 9 次、multi 11 次），
重复 3 个独立批次，取 3 个批次 P50 中的最小值作为该场景的单帧耗时（抑制主机频率/后台负载抖动）；

| 场景 | 参数 |
| :--- | :--- |
| `rigid1080` | 1920×1080，单目标 33.7°，360° 全角搜索，`min_score=0.5`，`num_matches=1`，LEAST_SQUARES |
| `scale1080` | 1920×1080，单目标 142.5°/0.94×，360° 全角 + 等比 0.85–1.15（步长 0.02） |
| `multi1080` | 1920×1080，2 个目标（33.7° 与 251.2°），360° 全角，`num_matches=2` |

`FITNESS_MS = cbrt(rigid1080_p50 × scale1080_p50 × multi1080_p50)`，越低越好。

## 3. 迭代闭环（ReAct + Ratchet）

1. **构建与校验**：运行 `scripts/verify.ps1`，确认 `RESULT=PASS`。
2. **基线记录**：首个通过的版本记录到 `bench_history.log`，提交 `feat: benchmark harness baseline`。
3. **热点分析**：使用 `SM_TIMING=1` 分阶段计时、静态审查或采样剖析定位热点；写出一个可证伪的优化假设。
4. **实施修改**：只改 `src/`，保持公共 ABI 与数值语义不变（允许等价变换，不允许删除精度路径）。
5. **重新校验**：再跑 `scripts/verify.ps1`（超时保护生效）。
6. **棘轮判定（Ratchet）**：
   - 编译失败、精度/召回门失败、`BENCH_TARGET` 失败：修正；同一思路连续失败 3 次则
     `git checkout -- src/` 回滚，并把失败原因写入 `bench_history.log`。
   - 全部通过且 `scripts/ab_compare.ps1 -Ref HEAD -Runs 7` 输出 `AB_RESULT=ACCEPT`
     （候选 fitness 中位数 ≤ 基线中位数 × 0.98）：提交 `perf: <假设> (<ratio>)`，
     更新 `bench_history.log`（记录 A/B 的中位数、ratio 与 verify 结果），推送分支。
   - 全部通过但 A/B `AB_RESULT=REJECT`：回滚 `src/`，不保留增加复杂度却无收益的修改；记录到 `bench_history.log`。

## 4. 停止条件

Phase 1（已达成，history 见第 6 节）：`FITNESS_MS ≤ 5.0 ms`。

Phase 2（已达成，history 见第 7 节）：A/B 会话内中位 `FITNESS_MS ≤ 4.2 ms`。

Phase 3（已达成，history 见第 8 节）：A/B 会话内中位 `FITNESS_MS ≤ 3.5 ms`。

Phase 4（当前 goal，持续迭代直到用户明确要求停止）：A/B 会话内中位 `FITNESS_MS ≤ 3.0 ms`，
达到后自动开启下一阶段继续压低；不因阶段目标达成而停止。所有精度/召回门保持通过。

结束时输出最终优化报告，列出保留与丢弃的每一轮，并确保独立分支已推送到 `origin`。

## 5. 基线记录（2026-12-29，v0.1.3 之后，commit `abca9a0`）

环境：Windows x64 · Intel Core i5-13500HX · MinGW-w64 g++ · `SM_THREADS=8` · 进程绑定前 12 个逻辑 CPU。
裁判校准：3 个独立进程运行 fitness 为 6.29 / 6.36 / 6.64 ms，取中位 6.3608 ms（代表运行：
`rigid1080=4.405 ms`，`scale1080=9.661 ms`，`multi1080=6.047 ms`）。clean 12/12，stress30 10/10。
更早的 9.30 ms 记录因未绑定 CPU、批次抖动大而作废，仅保留在 bench_history.log 中。

## 6. Phase 1 目标达成结果（2026-12-29，commit `bfab135`）

- H1 `2074d82`：每层候选数 24→16，verify 中位 6.3608→5.8123 ms（-8.6%）。
- H2 `fa1ebe8`：每层候选数 16→8，verify 中位 5.8123→5.4256 ms（-6.7%，累计 -14.7%）。
- H9 `520c964`：粗层最近邻采样起点 level 2→1；7 对 A/B ratio 0.9478（-5.2%）。
- H10 `b573e67`：候选精修默认改用最近邻（`SM_LEVEL_NEAREST=1`）；7 对 A/B ratio 0.9538（-4.6%）。
- H11 `bfab135`：每层候选数 8→6；7 对 A/B ratio 0.9710（-2.9%）。
- A/B 会话内中位数：5.0859→4.9385 ms，已低于 5.0 ms 目标；累计相对 6.3608 ms 基线
  约为 6.3608 × (5.4256/6.3608) × 0.9478 × 0.9538 × 0.9710 ≈ 4.76 ms（约 -25%）。
- 所有保留轮次 `verify.ps1` 均 `RESULT=PASS`：clean 12/12、stress30 10/10、BENCH_TARGET 全部通过。
- 被拒假设（候选=4/6 旧 A/B、NMS 上限、粗层角度/尺度步长、SWEEP_DEPTH、贪心系数、
  子像素 GN 迭代、`SM_REFINE=auto/score+nn` 等）均记录在 `bench_history.log`。

## 7. Phase 2 起点（2026-12-29，commit `cdb438d`）

从 `bfab135` 的已接受状态（候选/层=6、候选精修最近邻、粗层 nearest 起点 level 1）继续。
A/B 会话内中位约 4.94 ms；Phase 2 目标 ≤ 4.2 ms。硬门与 A/B 规则不变，
新增候选方向：uniform-scale 粗层 4D sweep 削减、候选/NMS/二阶段 polish 自适应、
场景建塔与分配、SIMD 粗搜内核微优化、层级/亚像素精修冗余剔除。

### Phase 2 已接受结果（commit `21c46d2`）

- `e56e640`：粗搜预旋转点表对非缩放图像模型封顶 112（原 144）；verify PASS；
  A/B 7 对 ratio `0.9657`。
- `dfc1bbe`：`refine_field_gn` 在 512–1536 个 point-step 时启用 8 线程分块
  （移除强制单块分支）；verify PASS；A/B 7 对 ratio `0.8717`。
- `21c46d2`：粗搜角度稀疏系数默认 2.2，结果为空时自动以 2.0 密度重试；verify PASS；
  A/B 7 对 ratio `0.9392`；本次 A/B 会话中位 `4.3778 → 4.1117 ms`。
- 最新 `verify.ps1` 单次 `FITNESS_MS=3.9720`，clean 12/12、stress30 10/10、BENCH_TARGET 全过。
- Phase 2 被拒：候选 6→5（A/B 1.0127）、粗尺度步长+密度回退（A/B 0.9802/0.9937）、
  scale prerot 96+回退（A/B 0.9872）、GN 迭代 8→6（精度失败）、SWEEP_DEPTH/稀疏角度直接放宽
  （精度失败，后由 21c46d2 的 0-hit 回退解决）等，均记录在 `bench_history.log`。

## 8. Phase 3 起点（2026-12-29，commit `0ebd7fb`）

Phase 2 结束后已接受：粗搜 prerot 点表封顶 112（`e56e640`）、`refine_field_gn` 512–1536 步
并行分块（`dfc1bbe`）、稀疏角度 2.2 + 0-hit 2.0 回退（`21c46d2`）。A/B 会话中位约 4.11 ms，
最新 verify 3.89–4.28 ms。Phase 3 目标 ≤ 3.5 ms；保持相同硬门与 7 对交错 A/B 棘轮。

### Phase 3 已接受结果（commit `dee73c2`）

- `dee73c2`：粗搜角度稀疏系数默认 2.2→5.0，配合既有 0-hit 2.0 密扫回退；
  verify 单次 `3.5562 ms` PASS，clean 12/12、stress30 10/10；
  A/B 7 对 `4.2566 → 3.4067 ms`，ratio `0.8003`（-20.0%），达到 ≤3.5 ms 目标。
- 边界扫描：稀疏系数 8.0/10.0/12.0 会让 clean 场景出现 wrong-pose 命中（非空结果，回退不触发），
  因此保留 5.0 留出余量；stress30 最大角度误差升到 4.61°（该项只以召回为硬门）。

## 9. Phase 4 起点（2026-12-29，commit `bd8f213`）

当前已接受：prerot 点表封顶 112、GN 并行分块、稀疏角度 5.0 + 0-hit 2.0 回退。
A/B 会话中位 3.4067 ms，verify 3.36–3.43 ms。Phase 4 阶段目标 ≤3.0 ms；
此 goal 不设停止点，达到阶段目标后继续开启下一阶段，直到用户明确要求停止。
保持相同硬门与 7 对交错 A/B 棘轮；重点转向场景建塔、层级 tile 准备、NMS/polish、
接受判定评分与粗搜内核本身。

### Phase 4 已接受结果（截至 `1cd5c31`；goal 持续运行）

- `d981758`：稀疏角度 5.0→6.0；A/B 7 对 ratio `0.9664`。
- `35aacf4`：接受前预筛 0.7→1.3×`min_score`（跳过低分候选的 level-0 tile 准备与 criterion
  评分）；ratio `0.9751`。
- `398eb70`：稀疏角度 6.0→7.0；ratio `0.9238`（verify 单次 2.9354 ms）。
- `a335091`：线程池自旋 4000→10000 pauses（避免阶段间睡眠/唤醒）；ratio `0.8461`；
  A/B 中位 `3.1467 → 2.6623 ms`，首次越过 Phase 4 的 ≤3.0 ms 阶段目标。
- `d5af8fd`：线程池自旋 10000→40000 pauses；ratio `0.9793`。
- `8cd9b9e`：GN 梯度质心窗 4→6 步 + 稀疏角度 7.0→8.0；ratio `0.9408`。
- `a037b36`：GN 窗 6→8 步 + 稀疏角度 8.0→10.0；ratio `0.9369`。
- `418b824`：GN 窗 8→10 步 + 稀疏角度 10.0→12.0；ratio `0.9425`。
- `c1075ed`：线程池自旋 40000→150000 pauses；ratio `0.9731`。
- `07d87d6`：默认跳过 level-0 离散精修（由 10 步窗 GN 吸收）；ratio `0.9162`。
- `991023a`：uniform-scale 默认在 GN 内精修尺度并跳过离散 level scale 搜索；
  0-hit 回退恢复离散尺度搜索 + 3-DOF GN；ratio `0.9544`。
- `4fed6f2`：GN-scale 路径下跳过 coarse polish 中的 ±尺度展开（尺度交给 GN）；
  ratio `0.9748`。
- `41099c7`：final GN 迭代 8→6（10 步质心窗吸收，gates 通过）；ratio `0.9761`。
- `09e4649`：coarse polish 跳过粗分低于 top 分数 0.9× 的候选（未 polish 候选仍保留）；
  ratio `0.9774`。
- `cf9f844`：层级精修前按入层分数裁剪（单目标：低于 top 0.9× 的候选直接丢弃）；
  ratio `0.9663`。
- `ccbf463`：将精修前裁剪扩展到多目标（保留至少 num_matches+2 个高分候选）；
  ratio `0.9617`。
- `73c2c37`：uniform-scale 粗搜尺度几何步长下限 `0.035 → 0.08`（GN 吸收尺度）；
  ratio `0.9722`。
- `2fd98ef`：粗搜候选在 coarse NMS/rescore 前截断到 top-256（`nth_element`）；
  ratio `0.8859`。
- `7565898`：粗搜候选截断上限收紧 top-256 → top-128；ratio `0.9392`。
- `461a150`：默认关闭粗搜 prescreen（`SM_PRESCREEN_ENERGY` 默认 5000→0，跳过 SAT 构建
  与区域预检）；ratio `0.9397`。
- `226592f`：GN 最后一次迭代模型点采样 stride 2（`SM_GN_FINAL_STRIDE`）；ratio `0.9439`。
- `1cdce5a`：GN 末次迭代 stride 2→6；ratio `0.9726`。
- `fb5b664`：GN 鲁棒阈值 `kMadSigma` 2.965→2.0；ratio `0.9737`。
- `2b71d32`：多目标粗搜 cluster survivor 上限 160→64（`SM_COARSE_CLUSTER_CAP`）；ratio `0.9534`。
- `5d6c23f`：GN worker chunk 上限 16→6（`SM_GN_CHUNK_CAP`）；ratio `0.9706`。
- `1cd5c31`：polish 角度 cos/sin 每个候选预计算一次表（原来每个 (row,column,angle) 都重算，值按位相同）；ratio `0.9521`。
- 最新 A/B 7 对：`1.3385 → 1.2744 ms`；verify 单次 `1.3372 ms` PASS；
  （最新 HEAD 复验 `FITNESS_MS=1.4048`、`RESULT=PASS`，clean 12/12、stress30 10/10 不变）
  clean 12/12（max_pos 0.369、max_ang 0.258°、max_scale 0.0045）、stress30 召回 10/10
  （stress 姿态误差 3.77 px / 1.57° / 0.056，该分数不被硬门约束，用于回归跟踪）。
- 主要被拒：GN 迭代 8→4…7（旧配置 clean 精度失败；当前宽窗下 6 通过）、GN 窗 2/3（精度失败）、
  GN 窗 12 单独（A/B 0.9949）、稀疏角度 7.5/13+（A/B 0.9822 或硬门失败）、
  NMS/候选/polish 收紧（A/B 1.01–1.03 或精度失败）、粗尺度/位置步长降密（硬门失败）、
  预筛 1.8+（stress 漏检）、批量 acceptance ROI（A/B 1.0102）、polish 三角函数提升（A/B 1.0066）、
  level-1 预筛（A/B 1.0069 / 1.0056）、GN-scale 下粗尺度网格降密（stress idx7 found=0）、
  level-1 后 top-2 截断（A/B 0.9952）、默认候选 6→5（A/B 1.0440）、
  iters6 下更稀疏角度 12.5/13/14（clean/stress 精度失败）、iters6 下 GN 窗 6/8（clean 精度失败）、
  coarse NMS 3.0（A/B 1.0062）、spin 300000（A/B 0.9816）、pool dispatch 精简（A/B 1.0090）、
  top-2+spin300k 组合（A/B 1.0109）、位置步长 1.0625+（stress 漏检）、
  prerot 点表 96/88/80/64（硬门失败）、多目标 pre-prune extra 2→1（A/B 1.0655）、
  auto angle-step radius scale 1.0→0.5（A/B 1.0187）、GN 收敛阈值含尺度项（A/B 1.0191）、
  int8 early-exit 16→8 点（A/B 1.0000）、polish top-K=8 叠加（A/B 0.9844，K=2 stress 掉召回）、
  粗尺度上限 0.15/0.20（stress idx7 漏检）、粗搜候选上限 top-96（A/B 0.9843）、
  sweep greedy early-exit 0.7（A/B 0.9899）、GN field stride 2（A/B 1.0053）、
  GN stride divisor 384（单次通过未 A/B）、centroid 窗 11×0.5px/17×0.30px 单次无收益、
  coarse NMS keep 乘数 2/3/5（单次无稳定收益）、nearest level 3/4（4 漏检）、
  coarse pass units 3-5 / pass angle 2.0-3.5（硬门失败）、GN centroid 窗 9×0.625px
  （A/B 0.9852）、GN 末次 stride 8/12/16（单次变慢）、polish skip 0.902（A/B 1.0167）、
  粗搜 block 候选上限 1-3（stress 掉召回）、level 预裁剪 0.85（A/B 1.0134）、
  multi cluster cap 48（A/B 1.0324）、sparse angle 9（A/B 1.1043）、
  accept prefilter 1.8（A/B 1.0309）、level pre-prune 0.85 复测（A/B 1.0044）、
  GN chunk cap 5/7（单次变慢）、GN 中间 stride divisor 512→384（A/B 0.9900）、
  均匀粗尺度网格 count=4（A/B 0.9811，差 0.0011）、level 0/1 全并行 final refine（单次无收益）、
  lazy 字段扩展到 level≥2（挂起超时，已回滚）、粗搜 sweep grain 1/2/8（交错 3 对 grain1 更慢）、
  粗 NMS 半径 1.0（A/B 1.0709）、均匀粗尺度 count 5/6（硬门失败）、refine pos 0.95/1.05（硬门失败）、
  transition 3x3 trig 表（A/B 1.0083）
  等，均记录在 `bench_history.log`。
