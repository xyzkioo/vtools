# 统一命令行与配置

[返回模块导航](../README.md)

项目命令行入口已收拢为两套清晰边界的 CLI：

## 1. Rust 离线加速 CLI（`vtools-core`）

无外部 Python 依赖，多线程 SIMD 执行：

```powershell
.\rust\target\release\vtools-core.exe dataset-check --data path\to\data.yaml
.\rust\target\release\vtools-core.exe image-resize --input imgs\ --width 640 --height 640 --mode fit
.\rust\target\release\vtools-core.exe filename-convert --dir dataset\ --dataset-format auto --dry-run
.\rust\target\release\vtools-core.exe diagnose-eval --gt gt.json --pred pred.json --output runs\diag
```

## 2. 统一 Python ML CLI（`python/cli.py`）

从仓库根目录执行，无需手动配置 `PYTHONPATH`：

```bash
python python/cli.py --help
python python/cli.py diagnostics --config python/diagnostics/config/config.yaml
python python/cli.py visualization --config python/visualization/config/config.yaml
python python/cli.py pytorch --config python/benchmark/config.yaml
python python/cli.py tensorrt --config python/benchmark/config.yaml
python python/cli.py consistency --config python/benchmark/config.yaml
python python/cli.py benchmark-all --config python/benchmark/config.yaml
python python/cli.py checkpoint --config python/benchmark/config.yaml
python python/cli.py env-check
python python/cli.py video-extract --help
python python/cli.py ndjson-to-yolo --help
python python/cli.py py2kmodel --help
python python/cli.py kmodel-validate --help
```

各模型工具的默认配置分别位于：
- 检测诊断：`python/diagnostics/config/config.yaml`
- 模型可视化：`python/visualization/config/config.yaml`
- 性能测速与一致性：`python/benchmark/config.yaml`
