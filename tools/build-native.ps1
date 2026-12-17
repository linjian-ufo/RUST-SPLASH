param(
    [ValidateRange(1,32)][int]$Jobs=8,
    [switch]$TestKernels,
    [switch]$HeadBench,
    [string]$BuildName='cuda-release',
    [string]$CudaArch='portable'
)
$ErrorActionPreference='Stop'
$env:VSLANG='1033'  # Keep Ninja's MSVC include scanner consistent on localized Windows.
$root = Split-Path $PSScriptRoot
if (!$env:INCLUDE -or !(Get-Command rc.exe -ErrorAction SilentlyContinue)) {
  $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
$env:CUDA_PATH = Join-Path $root '.cuda\v13.5'
$env:PATH = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\nvvm\bin;$env:CUDA_PATH\nvvm\bin\x64;$env:PATH"
$env:CUDACXX = "$env:CUDA_PATH\bin\nvcc.exe"
if ($BuildName -notmatch '^[a-zA-Z0-9_-]+$') {throw 'Invalid build directory name'}
$build = Join-Path $root "build\$BuildName"
if(!(Test-Path $env:CUDACXX)){throw 'Run python tools/fetch_cuda.py first.'}
# Clear any previous custom architecture list when returning to the portable build.
$archArgs = @('-UCMAKE_CUDA_ARCHITECTURES')
if ($CudaArch -ne 'portable') {
    $targets = & python -X utf8 "$PSScriptRoot\cuda_targets.py" select $CudaArch --nvcc $env:CUDACXX
    if ($LASTEXITCODE) {throw 'Invalid CUDA target list'}
    $archArgs = @("-DCMAKE_CUDA_ARCHITECTURES:STRING=$targets")
}
# CMake caches absolute source paths. Reconfigure once after moving this project.
$cacheArgs = @()
$cacheFile = Join-Path $build 'CMakeCache.txt'
if (Test-Path -LiteralPath $cacheFile) {
    $entry = Select-String -LiteralPath $cacheFile -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=' | Select-Object -First 1
    if ($entry -and ([IO.Path]::GetFullPath(($entry.Line -split '=',2)[1]) -ne (Join-Path $root 'native'))) {
        $cacheArgs = @('--fresh')
    }
}
& cmake @cacheArgs -S "$root\native" -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release @archArgs "-DCUDAToolkit_ROOT=$env:CUDA_PATH" "-DCMAKE_CUDA_COMPILER=$env:CUDACXX"
if ($LASTEXITCODE) {throw 'CMake configure failed'}
& python "$PSScriptRoot\msvc_includes.py" $build
if ($LASTEXITCODE) {throw 'MSVC dependency scanner setup failed'}
$targets=@('splash_cuda','splash_profile_test')
if ($TestKernels) {$targets+='splash_ple_test'}
if ($TestKernels) {$targets+='splash_video_test'}
if ($HeadBench) {$targets+='splash_head_bench'}
& cmake --build $build --target @targets -j $Jobs
if ($LASTEXITCODE) {throw 'CUDA build failed'}
& python -X utf8 "$PSScriptRoot\cuda_targets.py" verify $build --tool "$env:CUDA_PATH\bin\cuobjdump.exe"
if ($LASTEXITCODE) {throw 'CUDA architecture verification failed'}
& "$build\splash_profile_test.exe"
if ($LASTEXITCODE) {throw 'GPU profile selection checks failed'}
if ($TestKernels) {
  & "$build\splash_video_test.exe"
  if ($LASTEXITCODE) {throw 'CUDA temporal patch verification failed'}
  & "$build\splash_ple_test.exe"
  if ($LASTEXITCODE) {throw 'CUDA PLE verification failed'}
}
