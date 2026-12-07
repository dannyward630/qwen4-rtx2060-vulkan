param([string]$WorkDirectory = 'work/after')
$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path -LiteralPath $WorkDirectory).Path
$headers = Join-Path $workspace 'llama.cpp/ggml/include'
$lib = Join-Path $workspace 'build/ggml/src'
$runtime = Join-Path $workspace 'runtime'
if (-not (Test-Path -LiteralPath $runtime)) { $runtime = Join-Path $workspace 'build/bin' }
$source = Join-Path $PSScriptRoot 'check-direct-store.cpp'
$exe = Join-Path $runtime 'check-direct-store.exe'
$obj = Join-Path $workspace 'check-direct-store.obj'
& cl.exe /nologo /EHsc /O2 /std:c++17 /DGGML_SHARED "/I$headers" "/Fo$obj" "/Fe$exe" $source /link "/LIBPATH:$lib" ggml.lib ggml-base.lib
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Push-Location -LiteralPath $runtime
try {
    & $exe
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
