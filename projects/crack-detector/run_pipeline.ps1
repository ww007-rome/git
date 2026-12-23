param(
    [int]$Epochs = 16,
    [int]$Imgsz = 320,
    [int]$Batch = 16,
    [switch]$RegenerateData,
    [switch]$SkipTrain
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$root = (Resolve-Path (Join-Path $project '..\..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "未找到工作区本地环境：$python" }
$name = 'train_finetune_lr2e4'
$weights = Join-Path $project 'weights\crack_yolo12n_best.pt'

Push-Location $project
try {
    if ($RegenerateData) {
        & $python -X utf8 generate_data.py --overwrite
        if ($LASTEXITCODE -ne 0) { throw '数据生成失败' }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $project 'data\crack_yolo\dataset.yaml'))) {
        & $python -X utf8 generate_data.py
        if ($LASTEXITCODE -ne 0) { throw '数据生成失败' }
    }
    if (-not $SkipTrain) {
        & $python -u -X utf8 train.py --epochs $Epochs --imgsz $Imgsz --batch $Batch --name $name
        if ($LASTEXITCODE -ne 0) { throw '训练失败' }
    }
    $best = Join-Path $project "artifacts\runs\$name\weights\best.pt"
    if (-not (Test-Path -LiteralPath $best)) { throw "未找到训练权重：$best" }
    New-Item -ItemType Directory -Force -Path (Join-Path $project 'weights') | Out-Null
    Copy-Item -LiteralPath $best -Destination $weights -Force
    & $python -X utf8 evaluate.py --weights $weights --imgsz $Imgsz --split test
    if ($LASTEXITCODE -ne 0) { throw '测试集评估失败' }
    & $python -X utf8 predict.py --weights $weights --source (Join-Path $project 'data\crack_yolo\images\test') --output (Join-Path $project 'artifacts\predictions') --imgsz $Imgsz
    if ($LASTEXITCODE -ne 0) { throw '推理失败' }
    Write-Host '流水线完成：evaluate.py / predict.py 的结果在 artifacts 目录。'
}
finally {
    Pop-Location
}
