# 测试

在 Linux、Python 3.10 环境中，从仓库根目录执行以下命令。已按首页安装训练依赖时，可直接运行最后一行。

```bash
python -m pip install -r requirements.txt pytest==9.1.1
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

测试使用合成数据和小型模型，无需下载基座权重或训练语料。文件锁、进程身份和调度测试使用 Linux 的 `fcntl`、`/proc` 等接口。完整训练另需[训练环境](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#1-配置训练环境)。

- `test_clean_ablation_*` 检查特征提取、分类头、断点恢复、测试集启用条件、运行隔离和数值一致性。
- `test_remediated_dataset_contract.py` 检查标签约束、划分文件和校验记录。
- `test_paper_*`、`test_qwen3guard_*` 检查补充实验和原生模型对照。
- `test_package_*`、`test_verify_results.py` 检查结果打包、文件哈希、遗漏和意外改动。
- `test_publication.py` 核对当前导航链接和扰动集公开元数据。

[校验已发布的实验结果](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#校验公开结果)只需 Python 标准库，在 Windows 上也可运行。`experiment_results/` 内的源码快照仅作为证据保留，默认测试范围为本目录。
