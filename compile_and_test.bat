@echo off

set CXX=g++
set CXXFLAGS=-std=c++17 -O3 -Wall -mavx2 -mfma -mf16c
set INCLUDES=-I. -I.\include
set OUTPUT=test_flip.exe

echo Compiling main_flip.cpp with C++17...
%CXX% %CXXFLAGS% %INCLUDES% main_flip.cpp -o %OUTPUT%

if %ERRORLEVEL% EQU 0 (
    echo Compilation successful!
    if NOT "%~1"=="" (
        echo Running with input: %1
        %OUTPUT% %1
    )
) else (
    echo Compilation failed!
    pause
)
