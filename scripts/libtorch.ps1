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
# In C++20 MSVC treats a line beginning with "module atm_..." as a module
# declaration. Qualify the existing global type on just five declarations
# and their definitions. Do not redefine a C++ keyword or change system headers.
$manifest = Join-Path $PSScriptRoot '..\Cargo.toml'
$metadata = cargo metadata --manifest-path $manifest --locked --features torch --format-version 1 --filter-platform x86_64-pc-windows-msvc
if ($LASTEXITCODE -ne 0) { throw 'Could not locate the locked dependencies.' }
$binding = @(($metadata | ConvertFrom-Json).packages | Where-Object {
    $_.name -eq 'torch-sys' -and $_.version -eq '0.27.0'
})
if ($binding.Count -ne 1) { throw 'Review the Windows fix for this torch-sys version.' }
$source = Split-Path -Parent $binding[0].manifest_path
$local = Join-Path $root 'torch-sys-0.27.0-msvc'
$hashes = @{
    'torch_api.h' = 'b5120b143c396a0ed0c1ca19f3cad1dbe2b605351e2ab5eba2b536e17131bb97'
    'torch_api.cpp' = '3b416a34ff5a6dda9ec6e88ef8e6e8735228e2501ec3c2a01919d93217eaccea'
}
foreach ($name in $hashes.Keys) {
    $path = Join-Path $source "libtch\$name"
    if ((Get-FileHash $path -Algorithm SHA256).Hash -ne $hashes[$name]) {
        throw "Review the Windows fix for the changed $name."
    }
}
New-Item $local -ItemType Directory -Force | Out-Null
foreach ($item in 'Cargo.toml', 'build.rs', 'src', 'libtch') {
    Copy-Item -LiteralPath (Join-Path $source $item) -Destination $local -Recurse -Force
}
foreach ($name in $hashes.Keys) {
    $path = Join-Path $local "libtch\$name"
    $text = [IO.File]::ReadAllText($path)
    $pattern = '(?m)^module (?=atm_)'
    if ([regex]::Matches($text, $pattern).Count -ne 5) { throw "Unexpected declarations in $name." }
    [IO.File]::WriteAllText($path, [regex]::Replace($text, $pattern, '::module '))
}

$env:LIBTORCH = (Resolve-Path $destination).Path
$env:Path = "$env:LIBTORCH\lib;$env:Path"
Write-Output "LibTorch is ready. Use cargo --config scripts/windows.toml build --release --locked --features torch in this shell."
