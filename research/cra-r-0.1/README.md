# AstralLight-CRA Next · CRA-R/0.1

独立研究目录，不是正式训练工作树、Git worktree、发布或正式模型。初代文件只读；未读取训练/开发/盲测 payload 或正式 Checkpoint，未接入 GPU、远端、控制器、镜像或付费资源。CPU 参考通过只表示原型的数学与工程测试通过。

- [初代数学、计算图、梯度及验收证据](AUDIT.md)
- [CRA-R 数学、变体矩阵、参数与复杂度](DESIGN.md)
- [组合语料契约与适配](DATA.md)
- [后续 GPU 验证、机制筛选与架构×数据矩阵](EXPERIMENTS.md)
- [机器门禁 A01–A20](evidence/gates.json) · [执行证据](evidence/EXECUTION.md) · [SHA-256](evidence/SHA256SUMS)

## 本地复现

固定于该目录；建议 macOS arm64、CPython 3.12、PyTorch 2.8.0、支持 edition 2024 的 Rust/Cargo，需 `uv` 进行隔离环境设置。现有 `.venv` 是从本机缓存独立复制建立，不改变共享缓存、不运行旧环境，不需要 NumPy。其他机器准备与 ABI 匹配、来源可信的离线 wheelhouse 后运行：

```bash
cd /path/to/AstralLight-CRA-Next
root=$(pwd -P)
mkdir -p "$root/tmp"
UV_NO_CONFIG=1 UV_CACHE_DIR="$root/tmp/uv-cache" uv venv --offline --python /path/to/python3.12 "$root/.venv"
UV_NO_CONFIG=1 UV_CACHE_DIR="$root/tmp/uv-cache" uv pip install --offline --no-index --find-links /path/to/trusted-wheelhouse --python "$root/.venv/bin/python" -r requirements-cpu.txt
bash reproduce.sh
shasum -a 256 -c evidence/SHA256SUMS
```

在已建 `.venv` 的当前目录可直接运行最后两条。`reproduce.sh` 使用本目录自己的 Cargo home/target、环境、缓存、临时及 Checkpoint 路径；公开 API 的 CPU 前向拒绝 GPU tensors。Rust 测试覆盖候选选择、tie、重评分与手算结果；完整单 head 参考方程是独立 Python 标量 FP64。工作区根另有同名工程 `AstralLight.Next`，不要在其目录运行。

可独立重算初代本地所见源哈希（只读；上游活跃，工作树状态摘要可能自然变化）：

```bash
.venv/bin/python -IB evidence/source_stamp.py /path/to/AstralLight-CRA /path/to/AstralLight.Next
```

基础模式是 Token-only 的 LM CE。Mode C 由调用方在 forward 之后连接版本化监督，Mode B、真实高价值训练语料、增量 KV、目标规模 GPU 运行皆未验。CPU 示例诊断如下，仅处理自产模型与 Token，不读取原实验文件：

```bash
.venv/bin/python -B -c 'import torch; from cra_next.lm import PrototypeLM; from cra_next.diagnostics import interventions; x=torch.tensor([[1,2,3,1]]); torch.manual_seed(12); print(interventions(PrototypeLM().double(),x,torch.zeros_like(x)))'
```
