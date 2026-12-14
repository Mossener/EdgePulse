# Build shapematch: the C ABI DLL and the measurement probe.
#
# There was no build script in the tree, so the command had to be reconstructed from the artifacts:
#   dist/shapematch.dll      -- src/*.cpp + include/shapematch.def, statically linked
#   tools/sm_probe.exe       -- src/*.cpp + tools/sm_probe.cpp, statically linked (imports only
#                               KERNEL32 + msvcrt, so it does not depend on the DLL)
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

$toolchain = 'C:\Users\SZKES\tools\w64devkit\w64devkit\bin'
$gxx = Join-Path $toolchain 'g++.exe'
if (-not (Test-Path $gxx)) { throw "g++ not found at $gxx" }

# -O2 -mavx2 -mfma matches the shipped artifacts (the scoring kernel uses _mm256_fmadd_ps, which
# -mavx2 alone does not enable); -static* keeps the target machine free of a runtime.
$cxxflags = @('-O2', '-mavx2', '-mfma', '-std=c++17', '-funroll-loops', '-Iinclude', '-Isrc',
              '-DNDEBUG', '-fno-math-errno')
$ldflags = @('-static', '-static-libgcc', '-static-libstdc++')

# `lsq_*` are the closed-form refinement units: a normal-equation accumulator with a pivoted dense solve, an
# iterate over it, a projection, a distance-field scene adapter and the engine adapter. They are selected only by
# SM_LSQ_CHAIN=1, so with the variable unset they are linked but never executed and the guard pose is unchanged.
# They are built in because the engine adapter's branch in refine_best references them.
$core = @('src/capi.cpp', 'src/contour.cpp', 'src/image.cpp', 'src/model.cpp', 'src/search.cpp',
          'src/lsq_solver.cpp', 'src/lsq_pose_fit.cpp', 'src/lsq_project.cpp', 'src/lsq_field_scene.cpp',
          'src/lsq_engine_scene.cpp')

New-Item -ItemType Directory -Force -Path dist, build | Out-Null

function Build-Dll {
  Write-Host '== building dist/shapematch.dll =='
  # Quote the linker argument: PowerShell treats the comma in -Wl,... as an argument separator.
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
