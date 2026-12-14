param(
    [string]$Version = $(if ($env:SWIZZLE_VERSION) { $env:SWIZZLE_VERSION } else { "v0.2.1" }),
    [string]$Variant = $(if ($env:SWIZZLE_VARIANT) { $env:SWIZZLE_VARIANT } else { "" }),
    [string]$InstallDir = $(if ($env:SWIZZLE_INSTALL_DIR) { $env:SWIZZLE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Swizzle\bin" })
)

$ErrorActionPreference = "Stop"
$Repo = "Swizzle-AI/swizzle-runtime"
$VerNum = $Version.TrimStart("v")

if (-not $Variant) {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $Variant = "cuda"
    } else {
        $Variant = "cpu"
    }
}

$Archive = "swizzle-rt-$VerNum-windows-x86_64-$Variant.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$Url = "$BaseUrl/$Archive"

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("swizzle-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Archive
    Write-Host "Downloading Swizzle Runtime $Version ($Archive)..."
    try {
        Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    } catch {
        Write-Warning "Prebuilt Windows archive $Archive was not found for $Version."
        Write-Host "Build from source on Windows with:"
        Write-Host "  git clone https://github.com/$Repo.git; cd swizzle-runtime; cargo build --release --locked -p swizzle-cli"
        exit 1
    }

    $SumsPath = Join-Path $TmpDir "SHA256SUMS"
    try {
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS" -OutFile $SumsPath -UseBasicParsing
        $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match ([regex]::Escape($Archive) + '$') } | Select-Object -First 1
        if ($ExpectedLine) {
            $ExpectedHash = ($ExpectedLine -split '\s+')[0].ToLowerInvariant()
            $ActualHash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($ActualHash -ne $ExpectedHash) {
                throw "SHA256 mismatch for $Archive (expected $ExpectedHash, got $ActualHash)."
            }
            Write-Host "SHA256 verified."
        }
    } catch [System.Net.WebException] {
        # Checksum file optional if offline mirror omits it
    }

    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    $Bin = Get-ChildItem -Path $TmpDir -Filter "swizzle-rt.exe" -Recurse | Select-Object -First 1
    if (-not $Bin) {
        throw "swizzle-rt.exe not found inside $Archive."
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $Target = Join-Path $InstallDir "swizzle-rt.exe"
    Copy-Item -Path $Bin.FullName -Destination $Target -Force
    Write-Host "Installed swizzle-rt.exe (windows-x86_64-$Variant) to $Target"

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($UserPath -notlike "*$InstallDir*") {
        $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "Added $InstallDir to your User PATH (restart your terminal to use 'swizzle-rt')."
    }
    Write-Host "Run 'swizzle-rt --help' to get started."
} finally {
    Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
