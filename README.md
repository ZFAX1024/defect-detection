# 基于 EfficientAD 的工业图像异常检测与可视化系统

本项目是本科大三计算机视觉课程设计代码骨架，任务定义为：面向工业质检场景的产品表面缺陷检测与定位。主模型使用带预训练 PDN teacher 的 EfficientAD，baseline 使用 AutoEncoder 重建误差法，界面使用 Streamlit。

当前实验策略是：保留已有 AutoEncoder baseline 结果，只重训 EfficientAD，并重新汇总两类模型的对比指标。

## 1. GPU 要求

项目默认强制使用 NVIDIA GPU，不提供 CPU fallback。训练、测试、推理入口都会调用 `utils/device.py` 检查 CUDA；如果 `torch.cuda.is_available()` 为 `False`，脚本会直接退出。

本项目默认使用 Windows PowerShell + Anaconda 环境 `cv_pytorch`，不创建项目内 `.venv`。

```powershell
conda activate cv_pytorch
Set-Location "<项目根目录>"
python "scripts\check_cuda.py"
```

你的 RTX 5080 环境建议使用支持 Blackwell / `sm_120` 的 CUDA 12.8 或更新版本 PyTorch wheel。

## 2. 数据集放置方式

请手动下载 MVTec AD 数据集，并按如下结构放置：

```text
data/
    mvtec/
        bottle/
            train/
                good/
            test/
                good/
                broken_large/
                broken_small/
                contamination/
            ground_truth/
                broken_large/
                broken_small/
                contamination/
```

`data/` 不上传 GitHub，仓库只保留 `data/mvtec/README.md` 说明文件。

## 3. EfficientAD Teacher 权重

EfficientAD 当前使用预训练 PDN-S teacher。请把 teacher 权重放到固定路径：

```text
weights/efficientad/pdn_small_teacher.pth
```

可以直接从 Anomalib 官方 release 包下载并提取：

```powershell
conda activate cv_pytorch
Set-Location "<项目根目录>"
python "scripts\download_pdn_teacher.py"
python "scripts\check_teacher.py"
```

下载脚本会校验 Anomalib 源码声明的 SHA256，并从 zip 中提取 `pretrained_teacher_small.pth`。如果该文件不存在，EfficientAD 训练会直接报错退出，不会回退到随机 teacher。`weights/` 已加入 `.gitignore`，不要把 teacher 权重上传到 GitHub。

## 4. 快速检查

```powershell
conda activate cv_pytorch
Set-Location "<项目根目录>"
python "scripts\check_cuda.py"
python "scripts\check_dataset.py" --category bottle
python "scripts\download_pdn_teacher.py"
python "scripts\check_teacher.py"
```

`check_teacher.py` 只检查 PDN-S teacher 权重是否存在且结构可加载，不训练模型。

## 5. 正式实验

当前 `experiments/configs/*.yaml` 只重跑 EfficientAD。AutoEncoder baseline 的旧结果保留在 `results/autoencoder/`，最终汇总时继续参与对比。

```powershell
conda activate cv_pytorch
Set-Location "<项目根目录>"

python "experiments\run_category_experiment.py" --config "experiments\configs\bottle.yaml" --skip-test
python "experiments\run_category_experiment.py" --config "experiments\configs\metal_nut.yaml" --skip-test
python "experiments\run_category_experiment.py" --config "experiments\configs\leather.yaml" --skip-test

python "experiments\run_category_experiment.py" --config "experiments\configs\bottle.yaml" --skip-train --pixel-auroc
python "experiments\run_category_experiment.py" --config "experiments\configs\metal_nut.yaml" --skip-train --pixel-auroc
python "experiments\run_category_experiment.py" --config "experiments\configs\leather.yaml" --skip-train --pixel-auroc

python "experiments\compare_models.py" --metrics-dir "results" --output "results\metrics\summary.csv"
```

推荐实验类别：`bottle`、`metal_nut`、`leather`。推荐指标：image-level AUROC、pixel-level AUROC、平均推理时间和热力图案例。

## 6. 定性分析与轻量消融

正式实验完成后，可以生成报告中使用的定性案例图和轻量消融结果：

```powershell
conda activate cv_pytorch
Set-Location "<项目根目录>"

python "experiments\qualitative_case_study.py"
python "experiments\run_ablation.py" --category metal_nut --epochs 20 --pixel-auroc
```

输出位置：

- `results/analysis/qualitative_cases/`
- `results/analysis/ablation/`
- `checkpoints/ablation/`

## 7. Streamlit 界面

```powershell
conda activate cv_pytorch
Set-Location "<项目根目录>"
streamlit run "app.py"
```

界面支持上传工业产品图片、选择 EfficientAD 或 AutoEncoder、显示异常热力图、叠加图、异常分数和正常/异常判断。

## 8. GitHub 上传说明

以下内容不会上传：

- `data/`
- `weights/`
- `checkpoints/`
- `results/`
- `*.pth`、`*.pt`、`*.ckpt`

换电脑实验时，只需要重新安装依赖、放置 MVTec AD 数据集、放置 PDN teacher 权重，然后重新训练或复制本地 checkpoint。
