[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Bucle,
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$Oracle,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$BenchTokens,
    [string]$LongTokens,
    [string]$Python = 'python'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-RequiredPath {
    param([string]$Path, [string]$Kind, [string]$Label)

    if (-not (Test-Path -LiteralPath $Path -PathType $Kind)) {
        throw "${Label} not found: $Path"
    }
    (Resolve-Path -LiteralPath $Path).ProviderPath
}

function Invoke-Native {
    param([string]$Program, [string[]]$Arguments)

    # Windows PowerShell wraps redirected native stderr in ErrorRecords.
    # Keep stderr in the log and use the native exit code to judge success.
    $ErrorActionPreference = 'Continue'
    $PSNativeCommandUseErrorActionPreference = $false
    $global:LASTEXITCODE = $null
    & $Program @Arguments 2>&1 | ForEach-Object { $_.ToString() }
}

function Assert-NativeSuccess {
    param($ExitCode, [string]$Label, [string[]]$OutputLines)

    if ($null -eq $ExitCode) {
        throw "$Label could not start."
    }
    if ($ExitCode -ne 0) {
        throw ("$Label exited with code $ExitCode. " + ($OutputLines -join "`n"))
    }
}

function Invoke-Step {
    param([string]$Name, [scriptblock]$Action, [switch]$OneGpu)

    Write-Host "Running $Name..."
    $previousMask = $env:CUDA_VISIBLE_DEVICES
    try {
        if ($OneGpu) {
            $env:CUDA_VISIBLE_DEVICES = '0'
        } elseif (Test-Path Env:CUDA_VISIBLE_DEVICES) {
            Remove-Item Env:CUDA_VISIBLE_DEVICES
        }
        & $Action
        $status[$Name] = 'pass'
    } catch {
        $status[$Name] = 'FAIL'
        Write-Host "${Name}: $($_.Exception.Message)"
    } finally {
        if (Test-Path Env:CUDA_VISIBLE_DEVICES) {
            Remove-Item Env:CUDA_VISIBLE_DEVICES
        }
        if ($null -ne $previousMask) {
            $env:CUDA_VISIBLE_DEVICES = $previousMask
        }
    }
}

function Invoke-Benchmark {
    param([string]$Name, [string]$Tokens, [int]$Steps, [string]$LogPath)

    Add-Content -LiteralPath $LogPath -Encoding UTF8 -Value "`n$Name"
    $lines = @(Invoke-Native -Program $Bucle -Arguments @(
        'bench', $Model, '--device', 'cuda', '--steps', "$Steps", '--tokens-file', $Tokens
    ))
    $exitCode = $global:LASTEXITCODE
    $prefill = @($lines -cmatch '^prefill:')
    $decode = @($lines -cmatch '^decode:')
    if ($prefill.Count + $decode.Count -gt 0) {
        Add-Content -LiteralPath $LogPath -Encoding UTF8 -Value ($prefill + $decode)
    }
    if ($null -eq $exitCode) {
        Add-Content -LiteralPath $LogPath -Encoding UTF8 -Value 'Exit code: unavailable'
    } else {
        Add-Content -LiteralPath $LogPath -Encoding UTF8 -Value "Exit code: $exitCode"
    }
    if ($exitCode -ne 0 -and $lines.Count -gt 0) {
        Add-Content -LiteralPath $LogPath -Encoding UTF8 -Value (@('Command output:') + $lines)
    }
    Assert-NativeSuccess $exitCode 'bucle bench' $lines
    if ($prefill.Count -eq 0 -or ($Steps -gt 1 -and $decode.Count -eq 0)) {
        throw "Expected timing output is missing. See $LogPath."
    }
}

$cases = @('short', 'second', 'trace', 'decode', 'wrap', 'chat')
$status = [ordered]@{
    'Preflight' = 'skipped'
    'Gate: cache off' = 'skipped'
    'Gate: cache on, all GPUs' = 'skipped'
    'Gate: cache on, one GPU' = 'skipped'
    'Bench: one GPU, run 1' = 'skipped'
    'Bench: one GPU, run 2' = 'skipped'
    'Bench: all GPUs, run 1' = 'skipped'
    'Bench: all GPUs, run 2' = 'skipped'
    'Watchdog: long prompt, one GPU' = 'skipped'
}

try {
    Write-Host 'Checking inputs, Python/NumPy and GPU inventory...'
    $Bucle = Get-RequiredPath $Bucle Leaf 'Bucle executable'
    $Model = Get-RequiredPath $Model Leaf 'GGUF model'
    $Oracle = Get-RequiredPath $Oracle Container 'CPU oracle directory'
    foreach ($case in $cases) {
        foreach ($extension in 'f32', 'i32') {
            $null = Get-RequiredPath (Join-Path $Oracle "$case.cpu.$extension") Leaf 'CPU oracle dump'
        }
    }
    $compare = Get-RequiredPath (Join-Path $PSScriptRoot '..\compare\compare_cuda.py') Leaf 'CUDA comparison script'
    $null = Get-RequiredPath (Join-Path $PSScriptRoot '..\compare\prompts\chat.txt') Leaf 'Chat gate prompt'
    if ($BenchTokens) {
        $BenchTokens = Get-RequiredPath $BenchTokens Leaf 'Benchmark token IDs'
    }
    if ($LongTokens) {
        $LongTokens = Get-RequiredPath $LongTokens Leaf 'Watchdog token IDs'
    }
    $pythonCommand = Get-Command -Name $Python -CommandType Application -TotalCount 1 -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw "Python executable not found: $Python. Set -Python to the path to python.exe."
    }
    $Python = $pythonCommand.Source
    $pythonOutput = @(Invoke-Native -Program $Python -Arguments @('-c', 'import numpy'))
    Assert-NativeSuccess $global:LASTEXITCODE 'Python NumPy import (install NumPy for this interpreter)' $pythonOutput

    $Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
    $null = [IO.Directory]::CreateDirectory($Out)
    $environmentLog = Join-Path $Out 'environment.txt'
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    $cpu = (Get-CimInstance -ClassName Win32_Processor | ForEach-Object { $_.Name.Trim() }) -join '; '
    $ram = (Get-CimInstance -ClassName Win32_ComputerSystem).TotalPhysicalMemory
    Set-Content -LiteralPath $environmentLog -Encoding UTF8 -Value @(
        "Windows: $($os.Caption) $($os.Version) (build $($os.BuildNumber))"
        "CPU: $cpu"
        ('RAM: {0:F2} GiB' -f ($ram / 1GB))
        ''
        'nvidia-smi:'
    )
    $smi = Get-Command -Name 'nvidia-smi.exe' -CommandType Application -TotalCount 1 -ErrorAction SilentlyContinue
    if ($null -eq $smi) {
        throw 'nvidia-smi.exe not found on PATH. Check the NVIDIA driver installation.'
    }
    $gpuOutput = @(Invoke-Native -Program $smi.Source -Arguments @(
        '--query-gpu=index,name,driver_version,driver_model.current,display_active,memory.total', '--format=csv'
    ))
    $gpuExitCode = $global:LASTEXITCODE
    Add-Content -LiteralPath $environmentLog -Encoding UTF8 -Value ($gpuOutput + "Exit code: $gpuExitCode")
    Assert-NativeSuccess $gpuExitCode 'nvidia-smi GPU inventory' $gpuOutput
    $gpuCount = @($gpuOutput -match '^\s*\d+\s*,').Count
    if ($gpuCount -eq 0) {
        throw 'At least one NVIDIA GPU is required; nvidia-smi listed none.'
    }

    $version = @(Invoke-Native -Program $Bucle -Arguments @('--version'))
    $versionExitCode = $global:LASTEXITCODE
    Add-Content -LiteralPath $environmentLog -Encoding UTF8 -Value (@('', 'bucle --version:') + $version)
    Assert-NativeSuccess $versionExitCode 'bucle --version' $version

    $benchLog = Join-Path $Out 'bench.txt'
    $watchdogLog = Join-Path $Out 'watchdog.txt'
    if ($BenchTokens) {
        Set-Content -LiteralPath $benchLog -Encoding UTF8 -Value "128-step CUDA benchmark: $BenchTokens"
    }
    if ($LongTokens) {
        Set-Content -LiteralPath $watchdogLog -Encoding UTF8 -Value @(
            "One-step CUDA benchmark: $LongTokens"
            'A GPU reset (TDR, CUDA_ERROR_LAUNCH_TIMEOUT, or display flickering) here means a kernel ran past the Windows watchdog.'
        )
    }
    $status['Preflight'] = 'pass'
} catch {
    $status['Preflight'] = 'FAIL'
    Write-Host "Preflight: $($_.Exception.Message)"
}

if ($status['Preflight'] -eq 'pass') {
    $gates = @(
        @{ Id = 'off'; Name = 'Gate: cache off'; Cache = 0 }
        @{ Id = 'on'; Name = 'Gate: cache on, all GPUs'; Cache = 3072 }
        @{ Id = 'on1'; Name = 'Gate: cache on, one GPU'; Cache = 3072 }
    )
    foreach ($gate in $gates) {
        if ($gate.Id -eq 'on' -and $gpuCount -eq 1) {
            Write-Host "$($gate.Name): skipped (only one GPU detected)."
            continue
        }
        Invoke-Step -Name $gate.Name -OneGpu:($gate.Id -eq 'on1') -Action {
            $gateOut = Join-Path $Out "gates-$($gate.Id)"
            $gateLog = "$gateOut.log"
            $gateArgs = @($compare, $Model, '--bucle', $Bucle, '--reuse-cpu',
                '--cpu-dir', $Oracle, '--out', $gateOut, '--cases') + $cases
            if ($gate.Cache) {
                $gateArgs += @('--expert-cache-mib', "$($gate.Cache)")
            }
            Invoke-Native -Program $Python -Arguments $gateArgs |
                Tee-Object -LiteralPath $gateLog | Out-Host
            Assert-NativeSuccess $global:LASTEXITCODE "compare_cuda.py (see $gateLog)"
        }
    }

    if ($BenchTokens) {
        foreach ($gpuScope in 'one GPU', 'all GPUs') {
            foreach ($run in 1, 2) {
                $benchName = "Bench: $gpuScope, run $run"
                Invoke-Step -Name $benchName -OneGpu:($gpuScope -eq 'one GPU') -Action {
                    Invoke-Benchmark -Name $benchName -Tokens $BenchTokens -Steps 128 -LogPath $benchLog
                }
            }
        }
    }
    if ($LongTokens) {
        $watchdogName = 'Watchdog: long prompt, one GPU'
        Invoke-Step -Name $watchdogName -OneGpu -Action {
            Invoke-Benchmark -Name $watchdogName -Tokens $LongTokens -Steps 1 -LogPath $watchdogLog
        }
    }
}

Write-Output ''
Write-Output ('{0,-35} {1}' -f 'Step', 'Status')
Write-Output ('{0,-35} {1}' -f '----', '------')
foreach ($step in $status.GetEnumerator()) {
    Write-Output ('{0,-35} {1}' -f $step.Key, $step.Value)
}
if ($status.Values -contains 'FAIL') {
    exit 1
}
exit 0
