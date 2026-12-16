<#
.SYNOPSIS
    Hardened Windows PowerShell 5.1 babysitter script for RageBaitChessRL swarm.
.DESCRIPTION
    Periodically locates the target application window, verifies the swarm checkpoint
    has not reached RELEASE_COMPLETE, and sends a nudge prompt via Win32 + SendKeys.
#>
[CmdletBinding()]
param(
    [int]$IntervalMinutes = 305,
    [string]$WindowTitlePattern = 'Antigravity',
    [string]$NudgeText = 'Quota window refreshed: read SWARM_CHECKPOINT.md and resume RageBaitChessRL to the next gate.',
    [string]$CheckpointPath = 'c:\Users\nkris\Downloads\RageBaitChessRL\SWARM_CHECKPOINT.md',
    [string]$LogPath = 'c:\Users\nkris\Downloads\RageBaitChessRL\scripts\nudge-swarm.log',
    [switch]$DryRun,
    [int]$MaxCycles = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-Log {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [ValidateSet('INFO', 'WARN', 'ERROR')][string]$Level = 'INFO'
    )
    $nowLocal = [DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss zzz')
    $nowUtc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
    $line = "[$nowUtc | $nowLocal] [$Level] $Message"
    [Console]::WriteLine($line)

    try {
        $logDir = Split-Path -Path $LogPath -Parent
        if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {
            New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        }
        Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
    }
    catch {
        Write-Warning "Failed to write to log '$LogPath': $($_.Exception.Message)"
    }
}

function Initialize-Win32 {
    if (-not ('RageBait.Win32User32' -as [type])) {
        $code = @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace RageBait {
    public static class Win32User32 {
        public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

        [DllImport("user32.dll")]
        public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        public static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

        [DllImport("user32.dll")]
        public static extern int GetWindowTextLength(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern bool IsWindowVisible(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern bool IsIconic(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

        [DllImport("user32.dll")]
        public static extern bool SetForegroundWindow(IntPtr hWnd);

        public const int SW_RESTORE = 9;
        public const int SW_SHOW = 5;

        public static List<KeyValuePair<IntPtr, string>> GetVisibleWindows() {
            var results = new List<KeyValuePair<IntPtr, string>>();
            EnumWindows(delegate(IntPtr hWnd, IntPtr lParam) {
                if (!IsWindowVisible(hWnd)) {
                    return true;
                }
                int len = GetWindowTextLength(hWnd);
                if (len <= 0) {
                    return true;
                }
                var sb = new StringBuilder(len + 1);
                GetWindowText(hWnd, sb, sb.Capacity);
                string title = sb.ToString();
                if (!string.IsNullOrWhiteSpace(title)) {
                    results.Add(new KeyValuePair<IntPtr, string>(hWnd, title));
                }
                return true;
            }, IntPtr.Zero);
            return results;
        }
    }
}
'@
        Add-Type -TypeDefinition $code -Language CSharp
    }

    if (-not $DryRun) {
        Add-Type -AssemblyName System.Windows.Forms
    }
}

function Escape-SendKeysText {
    param([Parameter(Mandatory = $true)][string]$Text)
    # Escape SendKeys special characters: + ^ % ~ ( ) { } [ ]
    return [System.Text.RegularExpressions.Regex]::Replace($Text, '([+^%~(){}\[\]])', '{$1}')
}

function Test-CheckpointComplete {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) {
        return $false
    }
    if (-not (Test-Path -LiteralPath $Path)) {
        Write-Log -Message "Checkpoint file not found at '$Path' (continuing)." -Level 'WARN'
        return $false
    }
    $content = Get-Content -LiteralPath $Path -Raw -Encoding UTF8
    if ($null -ne $content -and $content -match 'RELEASE_COMPLETE') {
        Write-Log -Message "Checkpoint '$Path' contains RELEASE_COMPLETE. Exiting cleanly." -Level 'INFO'
        return $true
    }
    Write-Log -Message "Checkpoint '$Path' inspected: RELEASE_COMPLETE not present." -Level 'INFO'
    return $false
}

function Find-TargetWindows {
    param([string]$Pattern)
    $all = [RageBait.Win32User32]::GetVisibleWindows()
    $matched = @()
    foreach ($entry in $all) {
        if ($entry.Value -match $Pattern) {
            $matched += [PSCustomObject]@{
                Handle = $entry.Key
                Title  = $entry.Value
            }
        }
    }
    return $matched
}

function Send-NudgeToWindow {
    param(
        [Parameter(Mandatory = $true)][IntPtr]$Handle,
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][string]$Text,
        [switch]$IsDryRun
    )
    if ($IsDryRun) {
        Write-Log -Message "[DryRun] Would activate window '$Title' (0x$($Handle.ToString('X'))) and send: '$Text' + {ENTER}" -Level 'INFO'
        return
    }

    if ([RageBait.Win32User32]::IsIconic($Handle)) {
        [void][RageBait.Win32User32]::ShowWindow($Handle, [RageBait.Win32User32]::SW_RESTORE)
    }
    else {
        [void][RageBait.Win32User32]::ShowWindow($Handle, [RageBait.Win32User32]::SW_SHOW)
    }
    Start-Sleep -Milliseconds 150

    $activated = [RageBait.Win32User32]::SetForegroundWindow($Handle)
    if (-not $activated) {
        Write-Log -Message "SetForegroundWindow returned false for '$Title' (0x$($Handle.ToString('X'))); attempting SendKeys anyway." -Level 'WARN'
    }
    Start-Sleep -Milliseconds 250

    $escaped = Escape-SendKeysText -Text $Text
    [System.Windows.Forms.SendKeys]::SendWait("$escaped{ENTER}")
    Write-Log -Message "Sent nudge + {ENTER} to '$Title' (0x$($Handle.ToString('X')))." -Level 'INFO'
}

$exitReason = 'Completed'
$cycle = 0

try {
    Write-Log -Message "Starting nudge-swarm.ps1 (IntervalMinutes=$IntervalMinutes, WindowTitlePattern='$WindowTitlePattern', MaxCycles=$MaxCycles, DryRun=$($DryRun.IsPresent))." -Level 'INFO'
    Initialize-Win32

    while ($true) {
        $cycle++
        Write-Log -Message "--- Cycle $cycle started ---" -Level 'INFO'

        if (Test-CheckpointComplete -Path $CheckpointPath) {
            $exitReason = 'RELEASE_COMPLETE'
            break
        }

        $targets = @(Find-TargetWindows -Pattern $WindowTitlePattern)
        if ($targets.Count -eq 0) {
            Write-Log -Message "No visible window matched pattern '$WindowTitlePattern'." -Level 'WARN'
        }
        else {
            $target = $targets[0]
            Write-Log -Message "Matched $($targets.Count) window(s); targeting '$($target.Title)' (0x$($target.Handle.ToString('X')))." -Level 'INFO'
            Send-NudgeToWindow -Handle $target.Handle -Title $target.Title -Text $NudgeText -IsDryRun:$DryRun
        }

        if ($MaxCycles -gt 0 -and $cycle -ge $MaxCycles) {
            Write-Log -Message "Reached MaxCycles ($MaxCycles). Exiting." -Level 'INFO'
            $exitReason = 'MaxCyclesReached'
            break
        }

        if ($DryRun) {
            Write-Log -Message "[DryRun] Skipping $IntervalMinutes minute sleep." -Level 'INFO'
        }
        else {
            $sleepSeconds = [Math]::Max(1, $IntervalMinutes * 60)
            Write-Log -Message "Sleeping for $IntervalMinutes minute(s) ($sleepSeconds s). Press Ctrl+C to stop." -Level 'INFO'
            Start-Sleep -Seconds $sleepSeconds
        }
    }
}
catch [System.Management.Automation.PipelineStoppedException] {
    $exitReason = 'Interrupted (Ctrl+C / PipelineStopped)'
    Write-Log -Message "Shutdown requested via Ctrl+C / pipeline stop." -Level 'WARN'
}
catch {
    $exitReason = "Error: $($_.Exception.Message)"
    Write-Log -Message "Unhandled error: $($_.Exception.Message)" -Level 'ERROR'
    throw
}
finally {
    Write-Log -Message "nudge-swarm.ps1 shutting down ($exitReason) after $cycle cycle(s)." -Level 'INFO'
}
