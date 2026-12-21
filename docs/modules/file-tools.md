# 图片、视频与文件名工具

[返回模块导航](../README.md)

提供不加载模型的数据准备功能：多线程批量缩放、智能视频抽帧及图片与标注防环同步改名。

## 入口

```bash
# 内置 Rust 多线程核心（推荐；video-extract 需要本机安装 FFmpeg）
vtools-core image-resize --help
vtools-core video-extract --help
vtools-core filename-convert --help

# 视频抽帧也可通过 Python OpenCV 后端调用
python python/cli.py video-extract --help
```

## 输入与功能

| 工具 | 功能 | 依赖 |
| --- | --- | --- |
| `vtools-core image-resize` | 单图/目录；`fit` 保持比例、`stretch` 拉伸、`crop` 中心裁剪、EXIF 方向校正 | 无（内置 Rust SIMD） |
| `vtools-core video-extract` / `python python/cli.py video-extract` | 单视频/目录；支持 `--smart` 窗口挑最清晰帧、模糊过滤、`dHash` 去重、防撞名与 `ingest_manifest.json` | FFmpeg（Rust）或 OpenCV（Python） |
| `vtools-core filename-convert` | 普通图片、YOLO 同名标签、COCO `file_name` 两阶段防环原子改名；模板与 CSV 清单 | 无（内置 Rust） |

参数由各 CLI 提供，相对路径按当前工作目录解析。缩放和抽帧使用独立输出目录；文件名转换默认预览（`--dry-run`），显式 `--apply` 才修改输入。

## 输出

缩放默认在输入目录下生成 `resized/`。智能抽帧写入指定输出目录并生成 `ingest_manifest.json` 溯源清单。文件名转换可用 `--plan` 导出 CSV，COCO 修改前保留 JSON 备份。

## 使用边界

图片缩放不自动同步 YOLO/COCO 标签；裁剪或拉伸后须检查标注坐标。抽取每帧可能产生大量文件。改名前检查预览和引用关系，工具只维护它支持的标签格式。

视频抽帧详细说明：[python/video/README.md](../../python/video/README.md)。
