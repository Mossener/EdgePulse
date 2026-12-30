# EdgePulse immutable verification entrypoint.
# Compiles tests/bench_harness.cpp with the same optimization profile and core
# source list as tools/build.ps1, then runs accuracy + benchmark gates with a
# hard timeout. Immutable file: do not edit tests/, include/ or this script.
param(
  [switch]$Quick,
  [int]$TimeoutSeconds = 180
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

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
if (-not $gxx) { throw 'MinGW-w64 g++ not found. Set MINGW_BIN or add g++ to PATH.' }

$cxxflags = @('-O2', '-mavx2', '-mfma', '-std=c++17', '-funroll-loops', '-Iinclude', '-Isrc',
              '-DNDEBUG', '-fno-math-errno')
$ldflags = @('-static', '-static-libgcc', '-static-libstdc++')
$core = @('src/capi.cpp', 'src/contour.cpp', 'src/image.cpp', 'src/model.cpp', 'src/search.cpp',
          'src/lsq_solver.cpp', 'src/lsq_pose_fit.cpp', 'src/lsq_project.cpp', 'src/lsq_field_scene.cpp',
          'src/lsq_engine_scene.cpp')

New-Item -ItemType Directory -Force -Path build | Out-Null
$exe = Join-Path $root 'build/eval_harness.exe'
Write-Host '== compiling build/eval_harness.exe =='
& $gxx @cxxflags -o $exe @core tests/bench_harness.cpp @ldflags
if ($LASTEXITCODE -ne 0) { throw "harness build failed ($LASTEXITCODE)" }

$argsList = @()
if ($Quick) { $argsList += '--quick' }
$outFile = Join-Path $root 'build/verify_stdout.txt'
$errFile = Join-Path $root 'build/verify_stderr.txt'
# Pin worker count for reproducible benchmark numbers across iterations.
$env:SM_THREADS = '8'
# Pin the benchmark (and the children it inherits) to the first 12 logical CPUs
# (P-cores on hybrid CPUs). Without this, migrations to E-cores caused >20%
# run-to-run swings on the same binary. Revert with ProcessorAffinity = -1.
try {
  [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]0xFFF
} catch {
  Write-Host 'WARN: could not pin CPU affinity; benchmark numbers may be noisier'
}

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $exe
$psi.Arguments = ($argsList -join ' ')
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true
$p = [System.Diagnostics.Process]::Start($psi)
$outTask = $p.StandardOutput.ReadToEndAsync()
$errTask = $p.StandardError.ReadToEndAsync()
if (-not $p.WaitForExit($TimeoutSeconds * 1000)) {
  try { $p.Kill() } catch {}
  Write-Host "VERIFY_TIMEOUT after ${TimeoutSeconds}s"
  try { $partial = $outTask.Result; if ($partial) { $partial | Set-Content $outFile; Write-Host $partial } } catch {}
  exit 124
}
$outText = $outTask.Result
$errText = $errTask.Result
$outText | Set-Content -Encoding UTF8 $outFile
$errText | Set-Content -Encoding UTF8 $errFile
Write-Host $outText
if ($errText) { Write-Host '--- stderr ---'; Write-Host $errText }
$resultLine = Select-String -Path $outFile -Pattern '^RESULT=' | Select-Object -Last 1
if ($p.ExitCode -ne 0 -or -not $resultLine -or $resultLine.Line -ne 'RESULT=PASS') {
  Write-Host "VERIFY_FAIL exit=$($p.ExitCode)"
  exit 1
}
Write-Host 'VERIFY_OK'
exit 0
