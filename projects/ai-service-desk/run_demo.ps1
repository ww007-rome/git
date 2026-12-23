param(
    [int]$Port = 7860,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$root = (Resolve-Path (Join-Path $project '..\..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "未找到项目内环境 $python。请先阅读 README.md 的“环境”一节。"
}
$app = Join-Path $project 'app.py'
$arguments = @('-X', 'utf8', $app, '--port', "$Port")
if (-not $NoBrowser) { $arguments += '--open' }
& $python @arguments
