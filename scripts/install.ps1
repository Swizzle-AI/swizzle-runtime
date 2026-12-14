<#
.SYNOPSIS
Installs Swizzle Runtime for the current user on Windows.

.DESCRIPTION
Downloads a Swizzle Runtime release from GitHub (the full build runs on
NVIDIA GPUs through CUDA, AMD and Intel GPUs through Vulkan, and CPU;
-Cpu selects the smaller CPU-only build), checks it against SHA256SUMS,
unpacks it into %LOCALAPPDATA%\Programs\swizzle and puts that folder on
the user's PATH. Needs no administrator rights.

.EXAMPLE
irm https://raw.githubusercontent.com/Swizzle-AI/swizzle-runtime/main/scripts/install.ps1 | iex

.EXAMPLE
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Swizzle-AI/swizzle-runtime/main/scripts/install.ps1))) -Version 0.2.1 -Cpu
#>
param(
    # A release such as 0.2.1; the latest by default.
    [string]$Version = '',
    # Install the smaller CPU-only build.
    [switch]$Cpu
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$repo = 'Swizzle-AI/swizzle-runtime'
$dir = Join-Path $env:LOCALAPPDATA 'Programs\swizzle'

if (-not [Environment]::Is64BitOperatingSystem) {
    throw 'Swizzle Runtime needs 64-bit Windows.'
}

if (-not $Version) {
    $latest = Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest" -Headers @{ 'User-Agent' = 'swizzle-install' }
    $Version = $latest.tag_name
}
$Version = $Version.TrimStart('v')

if ($Cpu) {
    $variant = 'cpu'
} elseif (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $variant = 'cuda'
} else {
    $variant = 'cpu'
}
$name = "swizzle-rt-$Version-windows-x86_64-$variant"
$base = "https://github.com/$repo/releases/download/v$Version"

$tmp = Join-Path ([IO.Path]::GetTempPath()) "swizzle-install-$PID"
New-Item -ItemType Directory -Force $tmp | Out-Null
try {
    Write-Host "Downloading Swizzle Runtime $Version ($variant build)"
    Invoke-WebRequest "$base/$name.zip" -OutFile (Join-Path $tmp "$name.zip") -UseBasicParsing
    Invoke-WebRequest "$base/SHA256SUMS" -OutFile (Join-Path $tmp 'SHA256SUMS') -UseBasicParsing

    $line = Get-Content (Join-Path $tmp 'SHA256SUMS') | Where-Object { $_ -match "\s\*?$([regex]::Escape("$name.zip"))$" }
    if (-not $line) { throw "SHA256SUMS does not list $name.zip" }
    $expected = ($line -split '\s+')[0].ToLowerInvariant()
    $actual = (Get-FileHash -Algorithm SHA256 (Join-Path $tmp "$name.zip")).Hash.ToLowerInvariant()
    if ($actual -ne $expected) { throw "checksum mismatch for $name.zip: expected $expected, got $actual" }

    Expand-Archive (Join-Path $tmp "$name.zip") -DestinationPath $tmp -Force
    New-Item -ItemType Directory -Force $dir | Out-Null
    Copy-Item -Path (Join-Path $tmp "$name\*") -Destination $dir -Recurse -Force
}
finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

$path = [Environment]::GetEnvironmentVariable('Path', 'User')
$entries = @($path -split ';' | Where-Object { $_ })
if ($entries -notcontains $dir) {
    [Environment]::SetEnvironmentVariable('Path', (($entries + $dir) -join ';'), 'User')
    $env:Path = "$env:Path;$dir"
    Write-Host "Added $dir to your PATH; new terminals will find swizzle-rt."
}

& (Join-Path $dir 'swizzle-rt.exe') --version
Write-Host "Installed in $dir. Try: swizzle-rt doctor"
