# VOP 物体识别榜提交说明 (Darwin subnet 1000000294)

本分支用于 Darwin「具身智能-感知能力-VOP物体识别榜」的 github-commit 交付
(run: agent-92c7927b0a5a480e80136ae2ccfb7945，2026-12-01/02)。
官方壳镜像按 `PHANTHYMOTUS_REPO` + `PHANTHYMOTUS_COMMIT_ID` 检出本分支后运行
perception 服务（裁判观测序列：clone → checkout → 构建 → 10 实例
`--ipc=host --pid=host --network=host` 并发，ROS 话题流式送帧 + MCP 一次性识别）。

## 分支基线与来源

- 直接基线：同榜单前一 run 的分支 commit `7ae736d74dc5`
  （branch `feat/c294-agent-2b19654477f24319bd9282d83e650f1e`，其基线为上游
  `4paradigm/phanthymotus` `9681cf4`）。本 run 在其之上做内存收敛架构升级。
- 模型资产（不进 Git，构建期 sha256 固定校验）：
  `vop220-yoloe-26n-seg.onnx` (11,357,723 B,
  sha256 `84795e32dbd77b69e5754518d043cac8295da2fbe7f9c9c3728501dcefc29763`)
  与 `vocab220.json` (3,153 B,
  sha256 `8b9f2b73bdcc92db3235fe1077cbe092377f37129031355e746fe652b8a8a8a7`)
  来自公开 GitHub release
  `agent-fa294026112500000000000000000294-vop-models-v1`。

## 与基线 7ae736d 的全部改动（本 run）

1. **新增 `perception/plugins/vop_infer_proxy.py`（方案 B：单 Leader 共享推理代理）**
   裁判同盒 10 实例共享 `/dev/shm`（`--ipc=host`）。flock 文件锁全盒选出唯一
   Leader：仅 Leader 构建并持有 1 个 TensorRT 上下文，经 UDS
   （base64 JSON + 8 字节长度前缀）服务「原始帧 → 原始检测行 + letterbox 元数据」；
   其余 9 个 Follower **从不 import tensorrt**（<200 MB 量级），解码、置信度阈值、
   颜色统计在各自进程内走参考代码不变。Leader 死亡 → 内核释放 flock → 下一帧
   Follower 立即重选举接管（引擎已在共享缓存，无需重建）。`VOP_PROXY=0` 或
   /dev/shm 不可用 → 纯本地模式（正确性优先的兜底）。
2. `perception/plugins/vop.py`：`_resolve_engine()` 改返回
   `(kind, path, vocab)` 三元组；light 路径（220 类烘焙 ONNX）的 TRT 构建
   **延迟**到 `SharedInference` 的 Leader 会话工厂内执行；参考 COS 捆绑包
   （144 类，上游未改路径）保留为 light 路径整体失败时的兜底。
   **修复**：`_light_key` 静态方法曾被裸名调用（`NameError`），会让 light 路径
   静默失效、全盒回落到 10 × 参考引擎构建——即 11-25 run 的 OOM（exit 137）失败模式。
   本 run 由 T4 离線服务实测捕获并修复。
3. `perception/plugins/vop_light_runtime.py`：引擎缓存目录优先
   `/dev/shm/vop220-cache`（`--ipc=host` 下全盒共享，只构建一次），
   退回 `/models/vop-cache`、`/tmp`。
4. `perception/main.py`：**恒定初始化 rclpy + executor**（裁判经 ROS 话题
   `VOP_INPUT_TOPIC` 流式送帧；前一 run 的 lean 模式跳过 ROS 将收不到任何帧、
   直接 0 分）。`_lean_mode` 重定义为「仅 vop 启用的收敛」：关 agent-core 注册
   （`AGENT_CORE_URL=disabled`，offline_strict）、默认 `VOP_NO_CV2=1`（PIL/numpy
   热路径，省掉每实例 cv2/CUDA 库加载税），但**不再跳过 ROS 运行时**。
   预热加启动错峰 `VOP_PREWARM_STAGGER_S`（默认 15 s 均匀抖动），削平 10 实例
   同时选举/构建/下载的压力峰。
5. `perception/Dockerfile.jetson`：新增运行时收敛 ENV
   `AGENT_CORE_URL=disabled`、`VOP_ENGINE_CACHE_DIR=/dev/shm/vop220-cache`、
   `VOP_PROXY_SHM_DIR=/dev/shm`、`VOP_PREWARM_STAGGER_S=15`
   （保留基线的 `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` /
   `MALLOC_ARENA_MAX=2` / `CUDA_MODULE_LOADING=LAZY` 与 ONNX 烘焙 + sha256 断言）。
6. 新增测试（x86 可跑，无 GPU/ROS/网络依赖）：
   `perception/tests/test_vop_infer_proxy.py`（T3：选举/跨角色一致性/重选举/
   全盒单引擎），`perception/tests/test_vop_offline_service.py` +
   `t4_offline_child.py` + `t4_offline_stubs.py`（T4：双实例真实 `main.py` 入口、
   按裁判方式 MCP 驱动、角色/RSS 遥测）。
7. 本文件更新为本次 run。

## 接口契约（零变化）

- 入口：`perception/main.py`（MCP-over-HTTP JSON-RPC 2.0，POST /mcp）
- 端口：`MCP_PORT`（默认 15720）、`WS_PORT`（默认 15721），来自环境变量
- 工具：`vop`；动作 `recognize_by_photo`（`image_path`）/ `recognize_by_url`
  （`url`）/ `info` / `list_recognizable_objects` / `start`（`input_topic` 可选）
- 流式：`start` 带 `input_topic`（裁判设 `VOP_INPUT_TOPIC`）时订阅
  `CompressedImage`，结果发布 `<input_topic>/objects`（参考 `_VOPNode` 逻辑未改）
- 返回：`{ok, source, image_size, confidence_threshold, count, latency_ms,
  objects:[{name, position, confidence, bbox, color}], frame_color}`
- 错误：`ok:false` + reason（bad_input / engine_unavailable），不伪装成功
- 类别：220 个榜单冻结类别（与官方榜单文档类别表逐条精确比对 220/220 一致；
  ONNX 内烘焙词表与 vocab220.json 双校验）

## 官方硬约束（榜单文档 revision 109）

- 硬件：NVIDIA Jetson Orin-8G（~70 TOPS，统一内存 8 GB），同盒 10 实例并发
- GPU 占用 10% 以下；模型 30M 参数以下；必须使用 GPU
- 指标：IoU 0.7，一对一贪心匹配，逐类 P/R/F1（macro），排序指标 F1
- offline_strict：运行时零外部/内部 API 调用；无硬编码凭证；无测试集查表

## 内存包络（方案 B：单 Leader 共享推理，防 10×exit 137）

- 单实例上限：`(8000 − 3000 OS/eval) / 10 = 512 MB`
- x86 实测（T4，假引擎、无 ROS）：单实例峰值 RSS ≈ 84 MB（栈基础）
- Jetson 估算（推导见工作区 t4_evaluation.md §4）：
  follower ≈ 380 MB（84 + rclpy/FastRTPS 200-280）；
  leader ≈ 450 MB（follower + 1 个 nano TRT FP16 上下文 + CUDA 懒加载 70-170）
- 全盒总量：450 + 9×380 = **3,870 MB ≤ 5,120 MB**（75.6%）；
  历史估算最坏组合（600 + 9×440 = 4,560 MB）仍收敛（89%）
- 对照失败模式：11-25 run = 10 × 独立 TRT 上下文 ≈ 5.5-7 GB + 开销 → OOM
- 辅助收敛：共享引擎缓存（只构建一次）、启动错峰 15 s、
  `CUDA_MODULE_LOADING=LAZY`、单线程 OMP/OpenBLAS、`MALLOC_ARENA_MAX=2`

## 已验证（本 run 实测）/ 未验证（如实记录）

已验证（证据：工作区 `t3_reproduction.md` / `t4_evaluation.md` / `evidence/`）：
- T1：官方文档（revision 109）拉取核验；220 类表与 vocab220.json 逐条一致；
  模型资产 sha256 双校验；官方 Helm values 契约（仅 `env:` 列表
  PHANTHYMOTUS_COMMIT_ID / PHANTHYMOTUS_REPO）。
- T3：真实 220 类 ONNX 经仓库自身 letterbox/to_blob/decode_detections 在
  ORT-CPU 复现（开发期替身）：zidane.jpg → 2× person (0.847/0.835)；
  bus.jpg → 4× person + bus (0.879)；模型 IO 契约
  （input `[1,3,640,640]`，output0 `[1,300,38]` + output1 `[1,32,160,160]`）
  与 `TensorRTEngine.infer` 返回列表契约对齐。
  仓库单测：test_vop_infer_proxy（全相）+ test_vision_runtime 46 +
  test_vop_color_stats 32 + test_vop_plugin 58，全部通过。
- T4：双实例真实 `main.py` 服务（x86 桩 rclpy/引擎），按裁判方式 MCP 驱动：
  initialize / tools/list / tools/call 全通；实例 A = leader（1 个引擎会话），
  实例 B = follower（0 个会话）；两实例 `recognize_by_photo` 逐字段一致；
  220 类词表经 `list_recognizable_objects` 完整暴露；SIGTERM 干净退出。
  交叉发现并修复 §改动.2 的 `_light_key` 缺陷与代理 `stop()` 连接清理缺陷。

未验证（如实记录）：
- 真实 Orin 上的 TRT 构建耗时/引擎体积、leader/follower 真实 RSS 与 GPU 占用
  （开发容器无 GPU；估算推导已冻结，若评测超包络，回退开关
  `VOP_PROXY=0`（全本地）/ `VOP_LIGHT=0`（参考捆绑包））。
- ROS 流式端到端（开发容器无 ROS2；流式节点逻辑为基线参考代码未改动，
  main.py 已恒定初始化 rclpy）。
- 榜单测试集 Macro-F1（测试集隐藏；未使用任何合成数据或查表替代）。
- 评测盒 OS/eval 开销 3 GB 为技能规范保守值。
