# Scaling 调度器开发失败记录（已修复）

任务 `CRA-EXP-001/scaling-scheduler-v1`；责任人为主 Agent；只在 CRA 本地运行 Rust，无模型、正式训练或 tokenizer 操作。

- `cargo test --offline --locked -p cra-data --bin scaling-stream`，退出 `101`：两条合成夹具断言失败。初始预期误把 29 个编码 token 中的 5 个文档起点计为训练目标，导致预期独立目标数为 25 而非 24；因此检查点 25 已开始重复遍历。实际为 `(4−1)+(5−1)+(8−1)+(7−1)+(5−1)=24`。
- 同命令调整断言后仍退出 `101`：一条断言预期目标 50 时缺口为 10，实际为 12。限权下只有第一个来源的 14 个目标可重播，所以最多覆盖 38。更新计算和注释，不放松重复边界。
- 新增六个确切检查点的合成压力断言时，第一次 `rustfmt` 因缺失闭合符号退出 `1`，随后修复；没有写入证据或正式数据。
- 最终同命令 **5 passed / 0 failed / 0 ignored**，并通过 scoped Clippy、构建和两份 JSON 逐字节重放。命令、日志和时间见 [scaling-checks-v1.log](scaling-checks-v1.log)。生产 tokenizer、编码流、训练和恢复均未运行；合成结果不能记入训练消耗或真实库存。
