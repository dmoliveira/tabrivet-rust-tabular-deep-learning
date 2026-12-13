# Run in PowerShell on Windows x64. The PATH change stays in this process.
$ErrorActionPreference = 'Stop'
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'This installer targets Windows x64.' }
$root = Join-Path $PSScriptRoot '..\.deps'
$destination = Join-Path $root 'libtorch'
$sha = '390bdedd984c71c6b8120a99f7179269f8c17c4d53a3b00c76c73915eba5412f'
if (Test-Path $destination) {
    if ((Get-Content (Join-Path $destination '.archive-sha256')) -ne $sha) {
        throw 'Unexpected LibTorch installation. Move it aside before installing.'
    }
} else {
    $stage = Join-Path $root ([Guid]::NewGuid().ToString())
    New-Item $stage -ItemType Directory -Force | Out-Null
    try {
        $zip = Join-Path $stage 'libtorch.zip'
        Invoke-WebRequest -Uri 'https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.15.0%2Bcpu.zip' -OutFile $zip
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha) { throw 'LibTorch checksum mismatch.' }
        Expand-Archive -Path $zip -DestinationPath $stage
        Set-Content (Join-Path $stage 'libtorch\.archive-sha256') $sha
        Move-Item (Join-Path $stage 'libtorch') $destination
    } finally {
        Remove-Item $stage -Recurse -Force
    }
}
$env:LIBTORCH = (Resolve-Path $destination).Path
$env:Path = "$env:LIBTORCH\lib;$env:Path"
Write-Output "LibTorch is ready. Use cargo build --release --locked in this shell."
