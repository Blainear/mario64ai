# Upload to GitHub

The repo is initialized. To push to GitHub:

## 1. Remove git lock (if you see "index.lock" errors)

```powershell
Remove-Item -Force f:\mario64ai\.git\index.lock -ErrorAction SilentlyContinue
```

## 2. Add sm64-port (optional — large)

```powershell
cd f:\mario64ai
git add sm64-port/
```

Or skip sm64-port and document that users should clone [sm64-port](https://github.com/sm64-port/sm64-port) and copy `rl_server.c` / `rl_server.h` from this repo's root into `sm64-port/src/pc/`.

## 3. Commit

```powershell
cd f:\mario64ai
git add -A
git commit -m "Initial commit: Mario64 AI RL project"
```

## 4. Create repo on GitHub and push

1. Go to [github.com/new](https://github.com/new)
2. Create a new repository (e.g. `mario64ai`)
3. **Do not** initialize with README (we already have one)
4. Run:

```powershell
cd f:\mario64ai
git remote add origin https://github.com/blainear/mario64ai.git
git branch -M main
git push -u origin main
```

Or with SSH:

```powershell
git remote add origin git@github.com:blainear/mario64ai.git
git branch -M main
git push -u origin main
```

Your repo URL: `https://github.com/blainear/mario64ai`
