# Build EdgePulse (shapematch.dll C ABI + sm_probe.exe).
#
# Usage:  pwsh -File tools/build.ps1            # both
#         pwsh -File tools/build.ps1 -Target probe
#         pwsh -File tools/build.ps1 -Target dll
param(
  [ValidateSet('all', 'probe', 'dll')]
  [string]$Target = 'all'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Locate MinGW-w64 g++ from $env:MINGW_BIN, PATH, or common install locations.
$gxx = $null
if ($env:MINGW_BIN -and (Test-Path (Join-Path $env:MINGW_BIN 'g++.exe'))) {
  $gxx = Join-Path $env:MINGW_BIN 'g++.exe'
} elseif (Get-Command g++ -ErrorAction SilentlyContinue) {
  $gxx = (Get-Command g++).Source
} else {
  $candidates = @(
    (Join-Path $env:USERPROFILE 'tools/w64devkit/w64devkit/bin/g++.exe'),
    'C:/w64devkit/bin/g++.exe',
    'C:/msys64/mingw64/bin/g++.exe'
  )
  foreach ($c in $candidates) {
    if (Test-Path $c) { $gxx = $c; break }
  }
}
if (-not $gxx) {
  throw 'MinGW-w64 g++ not found. Add g++ to PATH or set $env:MINGW_BIN to the directory containing g++.exe.'
}

# -O2 -mavx2 -mfma matches the shipped artifacts (the scoring kernel uses _mm256_fmadd_ps, which
# -mavx2 alone does not enable); -static* keeps the target machine free of a runtime.
$cxxflags = @('-O2', '-mavx2', '-mfma', '-std=c++17', '-funroll-loops', '-Iinclude', '-Isrc',
              '-DNDEBUG', '-fno-math-errno')
$ldflags = @('-static', '-static-libgcc', '-static-libstdc++')

$core = @('src/capi.cpp', 'src/contour.cpp', 'src/image.cpp', 'src/model.cpp', 'src/search.cpp',
          'src/lsq_solver.cpp', 'src/lsq_pose_fit.cpp', 'src/lsq_project.cpp', 'src/lsq_field_scene.cpp',
          'src/lsq_engine_scene.cpp')

New-Item -ItemType Directory -Force -Path dist, build | Out-Null

function Build-Dll {
  Write-Host '== building dist/shapematch.dll =='
  & $gxx @cxxflags -shared -o dist/shapematch.dll @core `
        "include/shapematch.def" @ldflags '-Wl,--out-implib,dist/libshapematch.a'
  if ($LASTEXITCODE -ne 0) { throw "dll build failed ($LASTEXITCODE)" }
  $size = (Get-Item dist/shapematch.dll).Length
  Write-Host ("   dist/shapematch.dll  {0} bytes" -f $size)
}

function Build-Probe {
  Write-Host '== building tools/sm_probe.exe =='
  & $gxx @cxxflags -o tools/sm_probe.exe @core tools/sm_probe.cpp @ldflags
  if ($LASTEXITCODE -ne 0) { throw "probe build failed ($LASTEXITCODE)" }
  $size = (Get-Item tools/sm_probe.exe).Length
  Write-Host ("   tools/sm_probe.exe   {0} bytes" -f $size)
}

if ($Target -eq 'all' -or $Target -eq 'dll') { Build-Dll }
if ($Target -eq 'all' -or $Target -eq 'probe') { Build-Probe }
Write-Host 'done.'
