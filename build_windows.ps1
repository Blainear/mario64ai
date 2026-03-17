# Build SM64 as Windows .exe using MSYS2/MinGW (native vsync via DirectX)
# Requires MSYS2 installed: https://www.msys2.org/

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$sm64Dir = Join-Path $scriptDir "sm64-port"
$buildDir = Join-Path $scriptDir "build\us_pc"

# Find MSYS2 root
$msys2Roots = @(
    "C:\msys64",
    "C:\msys32",
    "$env:LOCALAPPDATA\Programs\msys64",
    "$env:USERPROFILE\msys64"
)
$msys2Root = $null
foreach ($r in $msys2Roots) {
    if (Test-Path (Join-Path $r "usr\bin\bash.exe")) {
        $msys2Root = $r
        break
    }
}

if (-not $msys2Root) {
    Write-Host "MSYS2 not found. Install from: https://www.msys2.org/" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "After installing:"
    Write-Host "  1. Open 'MSYS2 MinGW 64-bit' (NOT 'MSYS2 MSYS')"
    Write-Host "  2. Run: pacman -S unzip make git mingw-w64-x86_64-gcc mingw-w64-x86_64-glew mingw-w64-x86_64-SDL2 mingw-w64-x86_64-SDL python3"
    Write-Host "  3. Run: cd $($sm64Dir -replace '\\','/')"
    Write-Host "  4. Run: make VERSION=us -j8"
    Write-Host ""
    Write-Host "Or install MSYS2 to C:\msys64 and run this script again."
    exit 1
}

$msys2Bash = Join-Path $msys2Root "usr\bin\bash.exe"

# Verify baserom
if (-not (Test-Path (Join-Path $sm64Dir "baserom.us.z64"))) {
    Write-Host "baserom.us.z64 not found in $sm64Dir" -ForegroundColor Red
    exit 1
}

# Convert path for MSYS2 (e.g. F:\mario64ai -> /f/mario64ai)
$sm64Path = $sm64Dir -replace '^([A-Za-z]):', '/$1' -replace '\\', '/'
$buildPath = $buildDir -replace '^([A-Za-z]):', '/$1' -replace '\\', '/'

Write-Host "Building SM64 (US) for Windows..." -ForegroundColor Cyan
Write-Host "  Source: $sm64Dir"
Write-Host "  MSYS2:  $msys2Root"
Write-Host ""

# Use MinGW64 environment (required for Windows .exe build with DirectX)
$env:MSYSTEM = "MINGW64"
$buildCmd = "cd '$sm64Path' && make VERSION=us -j8 && mkdir -p '$buildPath' && cp build/us_pc/sm64.us.exe '$buildPath/'"
& $msys2Bash -lc $buildCmd
if ($LASTEXITCODE -ne 0) {
    Write-Host "Build failed. Exit code: $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Build complete. sm64.us.exe -> $buildDir" -ForegroundColor Green
Write-Host "Run with: $buildDir\sm64.us.exe" -ForegroundColor Gray
