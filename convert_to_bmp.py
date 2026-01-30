@echo off
REM compile_and_test_msvc.bat
REM Windows script using Microsoft Visual C++ compiler

echo ==========================================
echo Compiling Flip Test with MSVC
echo ==========================================
echo.

REM MSVC Compiler settings
set CXX=cl
set CXXFLAGS=/std:c++14 /O2 /W3 /EHsc
set AVX_FLAGS=/arch:AVX2

REM Source files
set TEST_FILE=test_flip_avx.cpp
set FLIP_FILE=flip.cpp
set OUTPUT=test_flip.exe

REM Include directories
set INCLUDES=/I. /I.\include

echo Compiling with MSVC: %CXXFLAGS% %AVX_FLAGS%
echo Files: %TEST_FILE% %FLIP_FILE%
echo.

%CXX% %CXXFLAGS% %AVX_FLAGS% %INCLUDES% %TEST_FILE% %FLIP_FILE% /Fe%OUTPUT%

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ==========================================
    echo Compilation successful!
    echo ==========================================
    echo.
    echo Executable created: %OUTPUT%
    echo.
    
    if "%~1"=="" (
        echo Usage: %OUTPUT% ^<input.bmp^>
        echo Example: %OUTPUT% CAR.bmp
    ) else (
        echo Running test with: %1
        echo.
        %OUTPUT% %1
    )
) else (
    echo.
    echo ==========================================
    echo Compilation failed!
    echo ==========================================
    pause
    exit /b 1
)

pause