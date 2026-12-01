# VOP 物体识别榜提交说明 (Darwin subnet 1000000294)

本分支用于 Darwin「具身智能-感知能力-VOP物体识别榜」的 github-commit 交付
(run: agent-2b19654477f24319bd9282d83e650f1e，2026-12-01)。
官方壳镜像 `harbor-contest.4pd.io/wanglimin/sut/robot_vop:0.0.1` 按
`PHANTHYMOTUS_REPO` + `PHANTHYMOTUS_COMMIT_ID` 检出本分支后运行 perception 服务，
`JP_VERSION=5` → JetPack 5.11 / TensorRT 8.5 (jp511) 引擎族。

## 本分支基线与来源

- 基线：上游 `4paradigm/phanthymotus` HEAD `9681cf4cf216c1b74afadce8e47229e2a3fa6cdb`
  （比历史 run 的基线 a391872 新：新增了 table_db 插件与若干上游改动）。
- lean 架构复用自同榜单历史 run（branch
  `agent-fa294026112500000000000000000294-vop-lean`，commit f20491f；历史产物，
  本次已全部重新核验并适配新基线），非本次首创。
- 模型资产（不进 Git，构建期 sha256 固定校验）：
  `vop220-yoloe-26n-seg.onnx` (11,357,723 B, sha256 84795e32dbd77b69e5754518d043cac8295da2fbe7f9c9c3728501dcefc29763)
  与 `vocab220.json` (3,153 B, sha256 8b9f2b73bdcc92db3235fe1077cbe092377f37129031355e746fe652b8a8a8a7)
  来自公开 GitHub release `agent-fa294026112500000000000000000294-vop-models-v1`。

## 与上游 9681cf4 的全部改动

1. `perception/config.yaml`：仅启用 `vop`；其余 14 个插件全部显式
   `enabled: false`（含上游新增的 `table_db`，以及代码默认启用的
   echo_cancellation / audio_mixer）。
2. `perception/main.py`：端口 env 化（MCP_PORT/WS_PORT，官方要求原文）；
   `_lean_mode()` 自动判定（启用插件集合 == {vop} 且 VOP_LEAN 未强制）；
   lean 分支跳过 rclpy/executor/agent-core 注册（AGENT_CORE_URL=disabled），
   默认 `VOP_NO_CV2=1`；`_prewarm_vop()` 后台预热（失败不致命）。
3. `perception/plugins/vop.py`：rclpy 惰性化（`_ros_node_class()` 工厂）；
   `_resolve_engine()` light path（烘焙 ONNX → 运行时 TRT 引擎），失败回落
   参考 COS 捆绑包（144 类预构建引擎，官方上游自带路径）；lean 下单飞加载；
   cv2 使用点走 `_no_cv2()` 守护的 PIL/numpy 后备。
4. `perception/plugins/vision_runtime.py`：新增 `imdecode_bytes` / `_resize_bgr`
   / `bgr_to_hsv_cv`（纯 numpy，OpenCV H 0-179 约定）与 `_no_cv2()`；
   解码路径（decode_detections 等）零改动。
5. `perception/plugins/vop_light_runtime.py`：新增（运行时 TRT 构建、文件锁、
   引擎缓存 /models/vop-cache、workspace 上限 VOP_TRT_WORKSPACE_MB=192、
   ultralytics 风格 JSON 元数据头）。本次修复 `find_vocab()` 环境变量名
   与文档不一致的问题（新增 `VOP_VOCAB_PATH`，保留旧名兼容）。
6. `perception/Dockerfile.jetson`：lean 精简版（同基础镜像
   `jetson-base:jp${JP_VERSION}-torch`、同 WORKDIR/CMD 布局），删除
   音频/ASR/TTS/OCR/pose/zxing 依赖层；新增运行时收敛 ENV：
   `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MALLOC_ARENA_MAX=2`、
   `CUDA_MODULE_LOADING=LAZY`（共享 8GB 盒多实例内存包络）。
7. `perception/VOP_SUBMISSION.md`：本文档。

## 接口契约（零变化，本次实测验证）

- 入口：`perception/main.py`（MCP-over-HTTP JSON-RPC 2.0，POST /mcp）
- 端口：`MCP_PORT`（默认 15720）、`WS_PORT`（默认 15721），必须来自环境变量
- 工具：`vop`；动作 `recognize_by_photo`（image_path 限定 /models、/tmp、/work）
  与 `recognize_by_url`（url）；辅助 `info` / `list_recognizable_objects`
- 返回：`{ok, source, image_size, confidence_threshold, count, latency_ms,
  objects:[{name, position, confidence, bbox, color}], frame_color}`
- 错误：`ok:false` + reason（bad_input / engine_unavailable），不伪装成功
- 类别：220 个榜单冻结类别（本次与官方榜单文档类别表逐条精确比对，220/220 一致）

## 官方硬约束（榜单文档 revision 109，2026-12-01 拉取）

- 硬件：NVIDIA Jetson Orin-8G（~70 TOPS，统一内存 8 GB），同盒多实例并发
- GPU 占用 10% 以下；模型 30M 参数以下；必须使用 GPU
- 指标：IoU 阈值 0.7，一对一贪心匹配，逐类 P/R/F1（macro），排序指标 F1

## 内存包络（方案 A 零 CUDA 税 lean）

- 单实例峰值（本次 x86 ORT-CPU 代理实测，重于 Orin TRT 实际路径）：~292 MB
- 双实例并发实测合计：~521 MB
- 预算：`per_instance_ceiling = (8000 − 3500) / N` → N=8 时 576 MB；
  实测单实例峰值 < 576 MB（x86 代理值，Orin 上只会更低）
- TRT 构建 workspace 上限 192 MB，引擎文件锁 + 共享缓存（多实例只构建一次）

## 已验证（本次 run）/ 未验证（如实记录）

已验证（证据见 /workspace/evidence/ 与 /workspace/*.json）：
- T1：官方文档（revision 109）经 lark-cli bot 身份拉取成功；220 类表与
  vocab220.json 逐条精确一致；release 资产 sha256 双校验通过。
- T3：`verify_t3_pipeline.py`（仓库自身 letterbox/to_blob/decode_detections/
  VisionEngineSession + ORT 替代 TensorRTEngine）：bus.jpg 检出
  person .910/.903/.861 + bus .900；zidane.jpg 检出 2× person .839/.825；
  峰值 RSS 214 MB。
- T4：lean 服务实机起服（x86 桩替代 TRT 构建），MCP initialize /
  tools/list / tools/call 全通；越权路径返回 ok:false bad_input；
  recognize_by_url 与 recognize_by_photo 结果一致；双实例并发各返回
  count=9；服务日志无外部 API 调用。

未验证（如实记录）：
- 真实 Orin 上的 TRT 引擎构建耗时/体积、实际 GPU 占用与 FPS
  （开发机无 GPU/TensorRT；代码路径与历史 run 相同）。
- 评测盒实际并发实例数（官方未公布；按 6–8 规划并留 2× 余量）。
- 榜单测试集 Macro-F1（测试集隐藏；官方训练集 zip 因容器内
  lark drive 下载 scope 缺失无法拉取，已记录阻塞，未使用任何合成数据替代）。
- 壳镜像内部行为（checkout → build → run 序列依据历史 run 文档推断）。
