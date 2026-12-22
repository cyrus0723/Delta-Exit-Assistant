[CmdletBinding()]
param(
    [string]$Version = "2.3.10"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$localAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $env:USERPROFILE "AppData\Local" }
$python = Join-Path $localAppData "Programs\Python\Python312\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "未找到 Python 3.12。请安装 Python 3.12 与 requirements.txt 中的依赖后重试。"
}

$releaseRoot = Join-Path $projectRoot "release"
$appDist = Join-Path $releaseRoot "app"
$buildDir = Join-Path $releaseRoot "build"
$specDir = Join-Path $releaseRoot "spec"
$assetsDir = Join-Path $projectRoot "assets"
$iconPath = Join-Path $assetsDir "icon.ico"

Push-Location $projectRoot
try {
    & $python -m PyInstaller --noconfirm --clean --onedir --windowed `
        --name "Delta-Exit-Assistant" `
        --paths "src" `
        --add-data "$assetsDir;assets" `
        --icon $iconPath `
        --distpath $appDist `
        --workpath $buildDir `
        --specpath $specDir `
        "src\app.py"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller 打包失败，退出代码：$LASTEXITCODE"
    }

    $appRoot = Join-Path $appDist 'Delta-Exit-Assistant'
    Copy-Item -Path (Join-Path $projectRoot 'packaging\*') -Destination $appRoot
    # Windows PowerShell 5.1 needs a BOM to read Chinese script text as UTF-8.
    $shortcutScript = Join-Path $appRoot 'create-shortcut.ps1'
    $scriptText = Get-Content -LiteralPath $shortcutScript -Raw -Encoding UTF8
    [System.IO.File]::WriteAllText($shortcutScript, $scriptText, [System.Text.UTF8Encoding]::new($true))
    $zipPath = Join-Path $releaseRoot "Delta-Exit-Assistant-Portable-$Version.zip"
    Compress-Archive -Path "$appRoot\*" -DestinationPath $zipPath -Force

    $isccCommand = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    $isccPath = if ($isccCommand) { $isccCommand.Source } else { $null }
    if (-not $isccPath) {
        $standardPaths = @(
            (Join-Path $localAppData "Programs\Inno Setup 6\ISCC.exe"),
            "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
            "C:\Program Files\Inno Setup 6\ISCC.exe"
        )
        foreach ($candidate in $standardPaths) {
            if (Test-Path -LiteralPath $candidate) {
                $isccPath = $candidate
                break
            }
        }
    }
    if (-not $isccPath) {
        throw "未找到 Inno Setup 6。请安装后重新运行此脚本。"
    }

    $cscPath = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe'
    if (-not (Test-Path -LiteralPath $cscPath)) {
        throw "未找到 .NET Framework C# 编译器，无法生成卸载入口。"
    }
    $uninstallLauncher = Join-Path $releaseRoot 'Uninstall-Delta-Exit-Assistant.exe'
    & $cscPath /nologo /target:winexe /out:$uninstallLauncher `
        /reference:System.Windows.Forms.dll 'installer\UninstallLauncher.cs'
    if ($LASTEXITCODE -ne 0) {
        throw "卸载入口编译失败，退出代码：$LASTEXITCODE"
    }

    $env:DELTA_EXIT_ASSISTANT_VERSION = $Version
    & $isccPath "installer\Delta-Exit-Assistant.iss"
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup 编译失败，退出代码：$LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
