# Building SM64 for Windows (.exe with native vsync)

The Windows build uses **DirectX 11** via MSYS2/MinGW, giving native vsync and better performance than running the Linux build under WSL.

## Quick start (if MSYS2 is installed)

```powershell
.\build_windows.ps1
```

Output: `build\us_pc\sm64.us.exe`

## Full setup

### 1. Install MSYS2

1. Download from [msys2.org](https://www.msys2.org/) and run the installer
2. Use default location `C:\msys64`
3. After install, run `pacman -Syuu` in the terminal (restart if prompted)

### 2. Install build dependencies

Open **"MSYS2 MinGW 64-bit"** (not "MSYS2 MSYS" – check the window title has "MINGW64"):

```bash
pacman -S unzip make git mingw-w64-x86_64-gcc mingw-w64-x86_64-glew mingw-w64-x86_64-SDL2 mingw-w64-x86_64-SDL python3
```

### 3. Build

**Option A – PowerShell script:**
```powershell
cd F:\mario64ai
.\build_windows.ps1
```

**Option B – Manual in MSYS2 MinGW 64-bit:**
```bash
cd /f/mario64ai/sm64-port
make VERSION=us -j8
```

The `.exe` is at `build/us_pc/sm64.us.exe`.

### 4. Run

```powershell
cd F:\mario64ai\build\us_pc
.\sm64.us.exe
```

For playback with recorded inputs, place `inputs.bin` in the same directory as the exe.
