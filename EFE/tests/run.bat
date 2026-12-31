@echo off
rem Builds one of these tests and runs it, for example:
rem   tests\run shock        tests\run star swing        tests\run merger 4 8 100
rem equations and gas run on the processor, all others on the graphics card. The comment at the top of each test says what it
rem compares with. First build EFE as Release in Visual Studio: the tests use what it has made.
setlocal
cd /d "%~dp0.."
for /f "usebackq delims=" %%v in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath`) do call "%%v\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
if not exist out\tests mkdir out\tests
set made=EFE\x64\Release
set flags=-std=c++17 -O3 -D_CRT_SECURE_NO_WARNINGS -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler "/EHsc /O2 /MD /W3 /nologo"
if exist tests\%1_test.cpp (
    nvcc %flags% tests\%1_test.cpp -o out\tests\%1.exe || exit /b 1
) else (
    nvcc %flags% -arch=sm_120 --expt-relaxed-constexpr tests\%1_test.cu %made%\grid.cu.obj %made%\evolve.cu.obj %made%\flow.cu.obj %made%\start.cu.obj %made%\star.obj %made%\probe.cu.obj %made%\horizon.cu.obj %made%\simulation.cu.obj %made%\film.cu.obj %made%\camera.cu.obj %made%\sky.obj -o out\tests\%1.exe || exit /b 1
)
set test=%1
shift
out\tests\%test%.exe %1 %2 %3 %4 %5 %6 %7 %8
if %errorlevel%==0 exit /b 0
echo %test% FAILED
exit /b 1
