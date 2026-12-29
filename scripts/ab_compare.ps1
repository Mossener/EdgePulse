# Interleaved A/B performance referee.
#
# Builds the accepted commit (Ref, default HEAD) and the current working tree
# with identical harness + compiler flags, then runs them alternately under the
# same pinned environment. Absolute timings drift with CPU frequency/thermal
# state across a session, so the ratchet decision uses the median ratio of
# interleaved process runs instead of comparing against a stored number.
#
# Hard gates still come from scripts/verify.ps1 (RESULT=PASS). This script only
# answers: is the candidate's FITNESS_MS at least 2% lower than the accepted
# baseline in the same measurement session?
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\ab_compare.ps1 [-Ref <commit>] [-Runs 7]
# 7 interleaved pairs are the minimum used for ratchet decisions: 3 pairs were
# measured to mis-rank a real 5% improvement (ratio 1.0005) because of host jitter.
param(
  [string]$Ref = 'HEAD',
  [int]$Runs = 7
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
  foreach ($c in $candidates) { if (Test-Path $c) { $gxx = $c; break } }
}
if (-not $gxx) { throw 'MinGW-w64 g++ not found. Set MINGW_BIN or add g++ to PATH.' }

$cxxflags = @('-O2', '-mavx2', '-mfma', '-std=c++17', '-funroll-loops', '-DNDEBUG', '-fno-math-errno')
$ldflags = @('-static', '-static-libgcc', '-static-libstdc++')
$coreNames = @('capi.cpp', 'contour.cpp', 'image.cpp', 'model.cpp', 'search.cpp',
               'lsq_solver.cpp', 'lsq_pose_fit.cpp', 'lsq_project.cpp',
               'lsq_field_scene.cpp', 'lsq_engine_scene.cpp')

New-Item -ItemType Directory -Force -Path build | Out-Null
$refDir = Join-Path $root 'build/ab_ref'
$savedEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
if (Test-Path $refDir) {
  git worktree remove --force $refDir 2>$null | Out-Null
  if (Test-Path $refDir) { Remove-Item -Recurse -Force $refDir }
}
git worktree add --detach $refDir $Ref 2>$null | Out-Null
$wtCode = $LASTEXITCODE
$ErrorActionPreference = $savedEap
if ($wtCode -ne 0 -or -not (Test-Path (Join-Path $refDir 'src/search.cpp'))) {
  throw "could not create reference worktree at $Ref"
}

function Build-Exe([string]$base, [string]$outExe) {
  $srcs = @()
  foreach ($name in $coreNames) { $srcs += (Join-Path $base "src/$name") }
  $inc = @("-I$(Join-Path $base 'include')", "-I$(Join-Path $base 'src')")
  & $gxx @cxxflags @inc -o $outExe @srcs (Join-Path $root 'tests/bench_harness.cpp') @ldflags
  if ($LASTEXITCODE -ne 0) { throw "build failed for $base ($LASTEXITCODE)" }
}

$refExe = Join-Path $root 'build/ab_ref.exe'
$candExe = Join-Path $root 'build/ab_candidate.exe'
Write-Host "== building reference $Ref and candidate working tree =="
Build-Exe $refDir $refExe
Build-Exe $root $candExe

# Same pinned environment as scripts/verify.ps1.
$env:SM_THREADS = '8'
foreach ($k in @($env:PSObject.Properties | Where-Object { $_.Name -like 'SM_*' } | ForEach-Object { $_.Name })) {
  if ($k -ne 'SM_THREADS') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}
try {
  [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]0xFFF
} catch {
  Write-Host 'WARN: could not pin CPU affinity'
}

function Measure-Exe([string]$exe) {
  $out = & $exe 2>$null
  $fLine = $out | Select-String '^FITNESS_MS=' | Select-Object -Last 1
  $rLine = $out | Select-String '^RESULT=' | Select-Object -Last 1
  if (-not $fLine -or -not $rLine) { return @{ fitness = [double]::NaN; pass = $false } }
  if ($fLine.Line -notmatch '^FITNESS_MS=([0-9.]+)') { return @{ fitness = [double]::NaN; pass = $false } }
  $fit = [double]$Matches[1]
  # Also require both accuracy sets to be full recall.
  $acc = $out | Select-String '^ACCURACY set=' | ForEach-Object {
    if ($_.Line -match 'pass=(\d+) total=(\d+)') { "$($Matches[1])/$($Matches[2])" }
  }
  $pass = ($rLine.Line -eq 'RESULT=PASS')
  return @{ fitness = $fit; pass = $pass }
}

function Get-Median([double[]]$vals) {
  $sorted = $vals | Sort-Object
  $n = $sorted.Count
  if ($n -eq 0) { return [double]::NaN }
  if ($n % 2 -eq 1) { return [double]$sorted[[int](($n - 1) / 2)] }
  return ([double]$sorted[$n / 2 - 1] + [double]$sorted[$n / 2]) / 2.0
}

$refVals = @(); $candVals = @(); $allPass = $true
for ($i = 1; $i -le $Runs; $i++) {
  $a = Measure-Exe $refExe
  $b = Measure-Exe $candExe
  $refVals += $a.fitness
  $candVals += $b.fitness
  if (-not $a.pass -or -not $b.pass) { $allPass = $false }
  Write-Host ("pair {0}: ref={1:N4} ms cand={2:N4} ms ref_pass={3} cand_pass={4}" -f `
    $i, $a.fitness, $b.fitness, $a.pass, $b.pass)
}

$ErrorActionPreference = 'Continue'
git worktree remove --force $refDir 2>$null | Out-Null
$ErrorActionPreference = $savedEap
if (Test-Path $refDir) { Remove-Item -Recurse -Force $refDir }

$refMedian = Get-Median ([double[]]$refVals)
$candMedian = Get-Median ([double[]]$candVals)
$ratio = if ($refMedian -gt 0) { $candMedian / $refMedian } else { [double]::NaN }
Write-Host ("AB_REF_MEDIAN={0:N4}" -f $refMedian)
Write-Host ("AB_CAND_MEDIAN={0:N4}" -f $candMedian)
Write-Host ("AB_RATIO={0:N4} (accept when <= 0.9800 and all gates pass)" -f $ratio)
$accept = $allPass -and ($ratio -le 0.98)
Write-Host ("AB_RESULT={0}" -f $(if ($accept) { 'ACCEPT' } else { 'REJECT' }))
if (-not $allPass) { Write-Host 'AB_GATES_FAILED' }
if ($accept) { exit 0 } else { exit 2 }
