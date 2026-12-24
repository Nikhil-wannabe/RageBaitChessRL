<#
.SYNOPSIS
    Pre-flight validator and clean staging script for deploying RageBaitChessRL to Hugging Face Spaces (Docker SDK).

.DESCRIPTION
    Validates and stages ONLY the allowlisted runtime bundle for Hugging Face Spaces,
    enforcing all HF2-B pre-flight gates in Windows PowerShell 5.1 compatible syntax:
      1. README.md contains valid HF Spaces YAML frontmatter (sdk: docker, app_port: 7860).
      2. models/ragebait_policy_cycle_3.pt matches the exact production SHA-256.
      3. Every runtime/staged file is strictly < 10 MB (10,485,760 bytes) — zero LFS required.
      4. Zero local path leaks (c:\Users\, C:/Users/), hardcoded hf_ tokens, or .env secrets.
      5. Zero forbidden files (bin/stockfish.exe, unused .pt, artifacts/, tests/, scripts/, etc.).
      6. Cleanly recreates $StageDir (in non-DryRun mode) and re-verifies staged bundle.
      7. Prints exact 3-step PowerShell 5.1 commands to push to Hugging Face Spaces.

.PARAMETER DryRun
    Validates all allowlisted files and pre-flight gates without creating or modifying $StageDir.

.PARAMETER StageDir
    Target staging directory (alias: -OutDir). Defaults to "dist\hf_space".

.PARAMETER SpaceUrl
    Target Hugging Face Space Git URL for the printed 3-step push instructions.
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [Alias("OutDir")]
    [string]$StageDir = "dist\hf_space",
    [string]$SpaceUrl = "https://huggingface.co/spaces/<YOUR_HF_USER>/RageBaitChessRL"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ExpectedModelSha256 = "DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962"
$MaxFileBytes = 10485760L  # 10 MB (10 * 1024 * 1024)

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([System.IO.Path]::IsPathRooted($StageDir)) {
    $StagePath = $StageDir
} else {
    $StagePath = Join-Path $RepoRoot $StageDir
}

function Fail-Gate {
    param([string]$Message)
    Write-Error "PRE-FLIGHT GATE FAILED: $Message"
    exit 1
}

function Get-RelativeUnixPath {
    param(
        [string]$BasePath,
        [string]$TargetPath
    )
    $baseNormalized = $BasePath.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    $rel = $TargetPath
    if ($TargetPath.StartsWith($baseNormalized, [System.StringComparison]::OrdinalIgnoreCase)) {
        $rel = $TargetPath.Substring($baseNormalized.Length)
    }
    return $rel.Replace('\', '/')
}

function Test-ForbiddenRelativePath {
    param([string]$RelPath)
    $forbiddenPatterns = @(
        '^bin/',
        '(?i)stockfish\.exe$',
        '^models/init\.pt$',
        '^models/.*smoke.*\.pt$',
        '^models/.*cycle_[012]\.pt$',
        '^artifacts/',
        '^tests/',
        '^scripts/',
        '^research/',
        '^SWARM_.*\.md$',
        '^COST_LEDGER\.md$',
        '^GAOKAO_REPORT\.json$',
        '^data/elo_tilt_stats\.json$',
        '(?i)(^|/)__pycache__(/|$)',
        '(?i)\.pyc$',
        '(?i)\.pyo$',
        '(?i)\.log$',
        '(?i)(^|/)\.env(\.|$)'
    )
    foreach ($pat in $forbiddenPatterns) {
        if ($RelPath -match $pat) {
            return $true
        }
    }
    return $false
}

function Test-IsTextFile {
    param([string]$RelPath)
    $name = [System.IO.Path]::GetFileName($RelPath)
    if ($name -eq "Dockerfile" -or $name -eq ".dockerignore") {
        return $true
    }
    $ext = [System.IO.Path]::GetExtension($RelPath).ToLowerInvariant()
    $textExts = @(".md", ".py", ".js", ".html", ".css", ".json", ".txt", ".yml", ".yaml", ".ps1", ".sh", ".svg", ".toml")
    return ($textExts -contains $ext)
}

Write-Host "=== RageBaitChessRL HF Spaces Pre-Flight ==="
Write-Host "Repo Root : $RepoRoot"
if ($DryRun) {
    Write-Host "Mode      : DRY-RUN (no files written)"
} else {
    Write-Host "Mode      : STAGE -> $StagePath"
}

# 1. Build allowlisted runtime bundle
$ExplicitRelPaths = @(
    "README.md",
    "Dockerfile",
    ".dockerignore",
    "requirements-hf.txt",
    "server.py",
    "data/humiliation_corpus.json",
    "data/transcript_corpus.json",
    "models/ragebait_policy_cycle_3.pt"
)

$AllowlistedFiles = New-Object System.Collections.Generic.List[object]
$SeenRelPaths = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)

foreach ($rel in $ExplicitRelPaths) {
    $full = Join-Path $RepoRoot ($rel.Replace('/', '\'))
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        Fail-Gate "Missing required allowlisted file: $rel"
    }
    $item = Get-Item -LiteralPath $full
    if ($SeenRelPaths.Add($rel)) {
        $AllowlistedFiles.Add([PSCustomObject]@{
            RelPath  = $rel
            FullPath = $item.FullName
            Length   = [int64]$item.Length
        })
    }
}

$SrcDir = Join-Path $RepoRoot "src"
if (-not (Test-Path -LiteralPath $SrcDir -PathType Container)) {
    Fail-Gate "Missing required directory: src/"
}
$SrcPyFiles = Get-ChildItem -Path $SrcDir -Filter "*.py" -File | Sort-Object Name
if ($SrcPyFiles.Count -eq 0) {
    Fail-Gate "No Python files found in src/"
}
foreach ($f in $SrcPyFiles) {
    $rel = Get-RelativeUnixPath -BasePath $RepoRoot -TargetPath $f.FullName
    if ($rel -match '(^|/)__pycache__(/|$)') { continue }
    if ($SeenRelPaths.Add($rel)) {
        $AllowlistedFiles.Add([PSCustomObject]@{
            RelPath  = $rel
            FullPath = $f.FullName
            Length   = [int64]$f.Length
        })
    }
}

$WebDir = Join-Path $RepoRoot "web"
if (-not (Test-Path -LiteralPath $WebDir -PathType Container)) {
    Fail-Gate "Missing required directory: web/"
}
$WebFiles = Get-ChildItem -Path $WebDir -Recurse -File | Sort-Object FullName
if ($WebFiles.Count -eq 0) {
    Fail-Gate "No files found in web/"
}
foreach ($f in $WebFiles) {
    $rel = Get-RelativeUnixPath -BasePath $RepoRoot -TargetPath $f.FullName
    if ($rel -match '(^|/)__pycache__(/|$)' -or $rel -match '(?i)\.(pyc|pyo)$') { continue }
    if ($SeenRelPaths.Add($rel)) {
        $AllowlistedFiles.Add([PSCustomObject]@{
            RelPath  = $rel
            FullPath = $f.FullName
            Length   = [int64]$f.Length
        })
    }
}

# Gate 5 (Allowlist check): Zero forbidden files
foreach ($entry in $AllowlistedFiles) {
    if (Test-ForbiddenRelativePath -RelPath $entry.RelPath) {
        Fail-Gate "Forbidden file matched in allowlist: $($entry.RelPath)"
    }
}

# Gate 1: README.md HF Spaces YAML frontmatter
$ReadmePath = Join-Path $RepoRoot "README.md"
$ReadmeContent = [System.IO.File]::ReadAllText($ReadmePath, [System.Text.Encoding]::UTF8)
if ($ReadmeContent -notmatch '(?s)\A---\r?\n(.*?)\r?\n---\r?\n') {
    Fail-Gate "README.md does not start with valid YAML frontmatter delimited by '---'."
}
$Frontmatter = $Matches[1]
if ($Frontmatter -notmatch '(?m)^\s*sdk\s*:\s*docker\s*$') {
    Fail-Gate "README.md YAML frontmatter missing 'sdk: docker'."
}
if ($Frontmatter -notmatch '(?m)^\s*app_port\s*:\s*7860\s*$') {
    Fail-Gate "README.md YAML frontmatter missing 'app_port: 7860'."
}
Write-Host "[PASS] Gate 1: README.md HF YAML frontmatter (sdk: docker, app_port: 7860)"

# Gate 2: Model SHA-256 verification
$ModelPath = Join-Path $RepoRoot "models\ragebait_policy_cycle_3.pt"
$ActualSha256 = (Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash.ToUpperInvariant()
if ($ActualSha256 -ne $ExpectedModelSha256) {
    Fail-Gate "Model SHA-256 mismatch. Expected $ExpectedModelSha256, got $ActualSha256"
}
Write-Host "[PASS] Gate 2: models/ragebait_policy_cycle_3.pt SHA-256 verified ($ActualSha256)"

# Gate 3: Every file strictly < 10 MB (10,485,760 bytes)
[int64]$TotalBytes = 0
[int64]$MaxSeenBytes = 0
$MaxSeenName = ""
foreach ($entry in $AllowlistedFiles) {
    $TotalBytes += $entry.Length
    if ($entry.Length -gt $MaxSeenBytes) {
        $MaxSeenBytes = $entry.Length
        $MaxSeenName = $entry.RelPath
    }
    if ($entry.Length -ge $MaxFileBytes) {
        Fail-Gate "File exceeds 10 MB limit ($MaxFileBytes bytes): $($entry.RelPath) ($($entry.Length) bytes)"
    }
}
$TotalMB = [math]::Round($TotalBytes / 1MB, 3)
$MaxMB = [math]::Round($MaxSeenBytes / 1MB, 3)
Write-Host "[PASS] Gate 3: All $($AllowlistedFiles.Count) files < 10 MB (max: $MaxSeenName = $MaxMB MB; total: $TotalMB MB)"

# Gate 4: Leak scan across all text/code files
$LeakCount = 0
foreach ($entry in $AllowlistedFiles) {
    if (-not (Test-IsTextFile -RelPath $entry.RelPath)) { continue }
    $text = [System.IO.File]::ReadAllText($entry.FullPath, [System.Text.Encoding]::UTF8)

    if ($text -match '(?i)c:\\users\\') {
        Write-Warning "Leak detected in $($entry.RelPath): Windows user path 'c:\Users\'"
        $LeakCount++
    }
    if ($text -match '(?i)c:/users/') {
        Write-Warning "Leak detected in $($entry.RelPath): POSIX-style user path 'C:/Users/'"
        $LeakCount++
    }
    if ($text -cmatch 'hf_[A-Za-z0-9]{20,}') {
        Write-Warning "Leak detected in $($entry.RelPath): hardcoded Hugging Face token 'hf_...'"
        $LeakCount++
    }
    if ($text -match '(?im)^\s*(HF_TOKEN|API_KEY|SECRET_KEY)\s*=\s*[''"]?[A-Za-z0-9_\-]{16,}') {
        Write-Warning "Leak detected in $($entry.RelPath): hardcoded .env secret assignment"
        $LeakCount++
    }
}
if ($LeakCount -gt 0) {
    Fail-Gate "Leak scan found $LeakCount violation(s) in staged text/code files."
}
Write-Host "[PASS] Gate 4: Leak scan clean (0 path/token/secret leaks)"

# Gate 6: Stage files when not in -DryRun mode
if (-not $DryRun) {
    if (Test-Path -LiteralPath $StagePath) {
        Remove-Item -LiteralPath $StagePath -Recurse -Force
    }
    New-Item -ItemType Directory -Path $StagePath -Force | Out-Null

    foreach ($entry in $AllowlistedFiles) {
        $destFile = Join-Path $StagePath ($entry.RelPath.Replace('/', '\'))
        $destParent = [System.IO.Path]::GetDirectoryName($destFile)
        if (-not (Test-Path -LiteralPath $destParent -PathType Container)) {
            New-Item -ItemType Directory -Path $destParent -Force | Out-Null
        }
        Copy-Item -LiteralPath $entry.FullPath -Destination $destFile -Force
    }

    # Re-verify staged directory
    $StagedActual = Get-ChildItem -Path $StagePath -Recurse -File
    if ($StagedActual.Count -ne $AllowlistedFiles.Count) {
        Fail-Gate "Staged file count mismatch: expected $($AllowlistedFiles.Count), found $($StagedActual.Count)"
    }
    [int64]$StagedBytes = 0
    foreach ($sf in $StagedActual) {
        $rel = Get-RelativeUnixPath -BasePath $StagePath -TargetPath $sf.FullName
        if (Test-ForbiddenRelativePath -RelPath $rel) {
            Fail-Gate "Forbidden file found in staging directory: $rel"
        }
        if ($sf.Length -ge $MaxFileBytes) {
            Fail-Gate "Staged file exceeds 10 MB: $rel ($($sf.Length) bytes)"
        }
        $StagedBytes += [int64]$sf.Length
    }
    if ($StagedBytes -ne $TotalBytes) {
        Fail-Gate "Staged byte total mismatch: expected $TotalBytes, got $StagedBytes"
    }
    $StagedModelPath = Join-Path $StagePath "models\ragebait_policy_cycle_3.pt"
    $StagedModelSha = (Get-FileHash -LiteralPath $StagedModelPath -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($StagedModelSha -ne $ExpectedModelSha256) {
        Fail-Gate "Staged model SHA-256 mismatch: $StagedModelSha"
    }
    Write-Host "[PASS] Gate 5/6: Cleanly staged $($StagedActual.Count) files ($TotalMB MB) to $StagePath"
} else {
    Write-Host "[PASS] Gate 5/6: Dry-run manifest verified ($($AllowlistedFiles.Count) files, $TotalMB MB, 0 forbidden files)"
}

Write-Host ""
Write-Host "=== Staged Manifest ($($AllowlistedFiles.Count) files, $TotalBytes bytes / $TotalMB MB) ==="
foreach ($entry in ($AllowlistedFiles | Sort-Object RelPath)) {
    Write-Host ("  {0,10:N0} B  {1}" -f $entry.Length, $entry.RelPath)
}

Write-Host ""
Write-Host "=== 3-Step PowerShell Push Commands (HF Spaces) ==="
Write-Host "1) cd `"$StageDir`"; git init; git checkout -b main"
Write-Host "2) git add .; git commit -m `"Deploy RageBaitChessRL to Hugging Face Spaces`""
Write-Host "3) git remote add space `"$SpaceUrl`"; git push -u space main --force"
Write-Host ""
exit 0
