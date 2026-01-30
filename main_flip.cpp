/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
*/

#pragma once

// ===============================
// Standard Headers
// ===============================
#include <iostream>
#include <chrono>
#include <vector>
#include <cstring>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <cstdint>

// ===============================
// SIMD Headers
// ===============================
#include <emmintrin.h>   // SSE2
#include <tmmintrin.h>   // SSSE3 (_mm_shuffle_epi8)
#include <smmintrin.h>   // SSE4.1
#include <immintrin.h>   // AVX / AVX2

// ===============================
// 1. Basic Type Definitions
// ===============================
typedef uint8_t  Rpp8u;
typedef int8_t   Rpp8s;
typedef uint16_t Rpp16u;
typedef int16_t  Rpp16s;
typedef uint32_t Rpp32u;
typedef int32_t  Rpp32s;
typedef float    Rpp32f;

#ifdef __ARM_NEON
typedef float16_t Rpp16f;
#else
// Placeholder for non-ARM platforms (do not use for arithmetic)
typedef short Rpp16f;
#endif

#include <filesystem>
namespace fs = std::filesystem;
// ===============================
// 2. ROI / Layout / Descriptor Types
// ===============================
typedef struct {
    Rpp32s l;
    Rpp32s t;
    Rpp32s r;
    Rpp32s b;
} RpptLTRB;

typedef enum {
    NHWC = 0,
    NCHW = 1,
    NFHWC = 2,
    NFCHW = 3
} RpptLayout;

typedef struct {
    Rpp32s x;
    Rpp32s y;
} RpptXY;

typedef enum {
    XYWH = 0,
    LTRB = 1
} RpptRoiType;

enum RppStatus {
    RPP_SUCCESS = 0,
    RPP_ERROR   = -1
};

typedef struct {
    RpptXY xy;
    Rpp32s roiWidth;
    Rpp32s roiHeight;
} RpptXYWH;

typedef struct {
    union {
        RpptXYWH xywhROI;
        RpptLTRB ltrbROI;
    };
} RpptROI;

typedef RpptROI* RpptROIPtr;

typedef struct {
    Rpp32u nStride;
    Rpp32u hStride;
    Rpp32u wStride;
    Rpp32u cStride;
} RpptStride;

typedef struct {
    Rpp32u n;
    Rpp32u h;
    Rpp32u w;
    Rpp32u c;
    RpptLayout layout;
    RpptStride strides;
} RpptDesc;

typedef RpptDesc* RpptDescPtr;

typedef struct {
    Rpp32u bufferMultiplier;
    Rpp32u channelParam;
} RppLayoutParams;

// ===============================
// 3. Utility Macros
// ===============================
#define RPPPIXELCHECK(value)   ((value) < 0 ? 0 : ((value) > 255 ? 255 : (value)))
#define RPPPIXELCHECKI8(value) ((value) < -128 ? -128 : ((value) > 127 ? 127 : (value)))
#define RPPPIXELCHECKF32(value) (value)

// ===============================
// 4. SIMD Constants & Masks
// ===============================
const __m128i xmm_px0 = _mm_setzero_si128();
const __m256  avx_p0  = _mm256_setzero_ps();
const __m128i xmm_pxConvertI8 = _mm_set1_epi8(-128);

// Sequential byte masks
const __m128i xmm_pxMask00To03 = _mm_setr_epi8(0,1,2,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask04To07 = _mm_setr_epi8(4,5,6,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask08To11 = _mm_setr_epi8(8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask12To15 = _mm_setr_epi8(12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

// RGB extraction
const __m128i xmm_pxMaskR = _mm_setr_epi8(0,3,6,9,12,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskG = _mm_setr_epi8(1,4,7,10,13,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskB = _mm_setr_epi8(2,5,8,11,14,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

// Mirrored RGB extraction
const __m128i xmm_pxMaskRMirror = _mm_setr_epi8(15,12,9,6,3,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskGMirror = _mm_setr_epi8(13,10,7,4,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskBMirror = _mm_setr_epi8(14,11,8,5,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

// Reverse byte blocks
const __m128i xmm_pxMask15To12 = _mm_setr_epi8(15,14,13,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask11To08 = _mm_setr_epi8(11,10,9,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask07To04 = _mm_setr_epi8(7,6,5,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask03To00 = _mm_setr_epi8(3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

const __m128i xmm_pxMask11To0 = _mm_setr_epi8(
    11,10,9,8,7,6,5,4,3,2,1,0,-1,-1,-1,-1
);

// ===============================
// 5. External Image Libraries
// ===============================
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// ===============================
// 6. Simple Image Container
// ===============================
struct Image {
    int width;
    int height;
    int channels;
    std::vector<Rpp8u> data;
};

// ===============================
// Forward Declarations
// ===============================
bool loadImage(const char* filename, Image& img);
bool saveImage(const char* filename, const Image& img);

void testFlipU8(const Image& input,
                bool horizontal,
                bool vertical,
                const char* outputFile);

void testFlipF32(const Image& input,
                 bool horizontal,
                 bool vertical,
                 const char* outputFile);

extern RppStatus flip_u8_u8_host(Rpp8u *srcPtr,
                                  RpptDescPtr srcDescPtr,
                                  Rpp8u *dstPtr,
                                  RpptDescPtr dstDescPtr,
                                  Rpp32u horizontalFlag,
                                  Rpp32u verticalFlag,
                                  RpptROIPtr roiPtr,
                                  RpptRoiType roiType,
                                  RppLayoutParams layoutParams);

extern RppStatus flip_f32_f32_host(Rpp32f *srcPtr,
                                    RpptDescPtr srcDescPtr,
                                    Rpp32f *dstPtr,
                                    RpptDescPtr dstDescPtr,
                                    Rpp32u horizontalFlag,
                                    Rpp32u verticalFlag,
                                    RpptROIPtr roiPtr,
                                    RpptRoiType roiType,
                                    RppLayoutParams layoutParams);

void testFlipU8(const Image& input, bool horizontal, bool vertical, const char* outputFile) {
    std::cout << "\n=== Testing U8 Flip ===" << std::endl;
    std::cout << "Horizontal: " << (horizontal ? "Yes" : "No") 
              << ", Vertical: " << (vertical ? "Yes" : "No") << std::endl;
    
    // Setup descriptors
    RpptDesc srcDesc, dstDesc;
    srcDesc.n = 1;
    srcDesc.h = input.height;
    srcDesc.w = input.width;
    srcDesc.c = input.channels;
    srcDesc.layout = RpptLayout::NHWC;
    
    srcDesc.strides.nStride = input.height * input.width * input.channels;
    srcDesc.strides.hStride = input.width * input.channels;
    srcDesc.strides.wStride = input.channels;
    srcDesc.strides.cStride = 1;
    
    dstDesc = srcDesc;
    
    // Setup ROI
    RpptROI roi;
    roi.xywhROI.xy.x = 0;
    roi.xywhROI.xy.y = 0;
    roi.xywhROI.roiWidth = input.width;
    roi.xywhROI.roiHeight = input.height;
    
    // Setup layout params
    RppLayoutParams layoutParams;
    layoutParams.bufferMultiplier = input.channels;
    layoutParams.channelParam = 1;
    
    // Allocate output
    Image output;
    output.width = input.width;
    output.height = input.height;
    output.channels = input.channels;
    output.data.resize(input.data.size());
    
    // Measure time
    auto start = std::chrono::high_resolution_clock::now();
    
    // Call flip function
    RppStatus status = flip_u8_u8_host(
        const_cast<Rpp8u*>(input.data.data()),
        &srcDesc,
        output.data.data(),
        &dstDesc,
        horizontal ? 1 : 0,
        vertical ? 1 : 0,
        &roi,
        RpptRoiType::XYWH,
        layoutParams
    );
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    if (status == RPP_SUCCESS) {
        std::cout << "✓ Flip operation successful" << std::endl;
        std::cout << "  Time: " << duration.count() << " µs" << std::endl;
        
        saveImage(outputFile, output);
    } else {
        std::cerr << "✗ Flip operation failed" << std::endl;
    }
}

bool loadImage(const char* filename, Image& img) {
    std::cout << "Loading image: " << filename << std::endl;
    
    int width, height, channels;
    unsigned char* data = stbi_load(filename, &width, &height, &channels, 0);
    
    if (!data) {
        std::cerr << "Failed to load image: " << stbi_failure_reason() << std::endl;
        return false;
    }
    
    img.width = width;
    img.height = height;
    img.channels = channels;
    
    // Copy data to vector
    size_t dataSize = width * height * channels;
    img.data.resize(dataSize);
    std::memcpy(img.data.data(), data, dataSize);
    
    // Free stb_image data
    stbi_image_free(data);
    
    std::cout << "✓ Image loaded: " << width << "x" << height 
              << " (" << channels << " channels)" << std::endl;
    
    return true;
}

void processFolderF32(const fs::path& folderPath)
{
    for (const auto& entry : fs::directory_iterator(folderPath))
    {
        if (!entry.is_regular_file())
            continue;

        fs::path imgPath = entry.path();
        std::string ext = imgPath.extension().string();

        // Simple image filter
        if (ext != ".jpg" && ext != ".png" && ext != ".bmp" && ext != ".tga")
            continue;

        std::cout << "\nProcessing: " << imgPath.string() << std::endl;

        Image input;
        if (!loadImage(imgPath.string().c_str(), input))
        {
            std::cerr << "Skipping file (load failed)\n";
            continue;
        }

        std::string baseName = imgPath.stem().string();

        testFlipF32(input, true,  false, (baseName + "_f32_h.jpg").c_str());
        testFlipF32(input, false, true,  (baseName + "_f32_v.jpg").c_str());
        testFlipF32(input, true,  true,  (baseName + "_f32_hv.jpg").c_str());
    }
}

bool saveImage(const char* filename, const Image& img) {
    // Determine format from extension
    std::string fname(filename);
    size_t dotPos = fname.find_last_of('.');
    
    if (dotPos == std::string::npos) {
        std::cerr << "No file extension found" << std::endl;
        return false;
    }
    
    std::string ext = fname.substr(dotPos + 1);
    
    // Convert extension to lowercase
    for (char& c : ext) {
        c = tolower(c);
    }
    
    int result = 0;
    
    if (ext == "jpg" || ext == "jpeg") {
        result = stbi_write_jpg(filename, img.width, img.height, 
                                img.channels, img.data.data(), 90);
    } else if (ext == "png") {
        result = stbi_write_png(filename, img.width, img.height, 
                                img.channels, img.data.data(), 
                                img.width * img.channels);
    } else if (ext == "bmp") {
        result = stbi_write_bmp(filename, img.width, img.height, 
                                img.channels, img.data.data());
    } else if (ext == "tga") {
        result = stbi_write_tga(filename, img.width, img.height, 
                                img.channels, img.data.data());
    } else {
        std::cerr << "Unsupported format: " << ext << std::endl;
        return false;
    }
    
    if (result) {
        std::cout << "✓ Saved: " << filename << std::endl;
        return true;
    } else {
        std::cerr << "Failed to save image" << std::endl;
        return false;
    }
}

void testFlipF32(const Image& input, bool horizontal, bool vertical, const char* outputFile) {
    std::cout << "\n=== Testing F32 Flip ===" << std::endl;
    std::cout << "Horizontal: " << (horizontal ? "Yes" : "No") 
              << ", Vertical: " << (vertical ? "Yes" : "No") << std::endl;
    
    // Convert to float32
    std::vector<Rpp32f> inputF32(input.data.size());
    for (size_t i = 0; i < input.data.size(); i++) {
        inputF32[i] = input.data[i] / 255.0f;
    }
    
    // Setup descriptors
    RpptDesc srcDesc, dstDesc;
    srcDesc.n = 1;
    srcDesc.h = input.height;
    srcDesc.w = input.width;
    srcDesc.c = input.channels;
    srcDesc.layout = RpptLayout::NHWC;
    
    srcDesc.strides.nStride = input.height * input.width * input.channels;
    srcDesc.strides.hStride = input.width * input.channels;
    srcDesc.strides.wStride = input.channels;
    srcDesc.strides.cStride = 1;
    
    dstDesc = srcDesc;
    
    // Setup ROI
    RpptROI roi;
    roi.xywhROI.xy.x = 0;
    roi.xywhROI.xy.y = 0;
    roi.xywhROI.roiWidth = input.width;
    roi.xywhROI.roiHeight = input.height;
    
    // Setup layout params
    RppLayoutParams layoutParams;
    layoutParams.bufferMultiplier = input.channels;
    layoutParams.channelParam = 1;
    
    // Allocate output
    std::vector<Rpp32f> outputF32(inputF32.size());
    
    // Measure time
    auto start = std::chrono::high_resolution_clock::now();
    
    // Call flip function
    RppStatus status = flip_f32_f32_host(
        inputF32.data(),
        &srcDesc,
        outputF32.data(),
        &dstDesc,
        horizontal ? 1 : 0,
        vertical ? 1 : 0,
        &roi,
        RpptRoiType::XYWH,
        layoutParams
    );
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    if (status == RPP_SUCCESS) {
        std::cout << "✓ Flip operation successful" << std::endl;
        std::cout << "  Time: " << duration.count() << " µs" << std::endl;
        
        // Convert back to uint8
        Image output;
        output.width = input.width;
        output.height = input.height;
        output.channels = input.channels;
        output.data.resize(outputF32.size());
        
        for (size_t i = 0; i < outputF32.size(); i++) {
            output.data[i] = static_cast<Rpp8u>(outputF32[i] * 255.0f);
        }
        
        saveImage(outputFile, output);
    } else {
        std::cerr << "✗ Flip operation failed" << std::endl;
    }
}
// Global SIMD constants
inline void rpp_store48_f32pln3_to_u8pln3_avx(Rpp8u *dstPtrR, Rpp8u *dstPtrG, Rpp8u *dstPtrB, __m256 *p)
{
    __m256i pxCvt;
    __m128i px[4];

    pxCvt = _mm256_cvtps_epi32(p[0]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for R */
    pxCvt = _mm256_cvtps_epi32(p[1]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for R */
    px[0] = _mm_packus_epi16(px[2], px[3]);    /* pack pixels 0-15 for R */
    pxCvt = _mm256_cvtps_epi32(p[2]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for G */
    pxCvt = _mm256_cvtps_epi32(p[3]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for G */
    px[1] = _mm_packus_epi16(px[2], px[3]);    /* pack pixels 0-15 for G */
    pxCvt = _mm256_cvtps_epi32(p[4]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for B */
    pxCvt = _mm256_cvtps_epi32(p[5]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for B */
    px[2] = _mm_packus_epi16(px[2], px[3]);    /* pack pixels 0-15 for B */
    _mm_storeu_si128((__m128i *)dstPtrR, px[0]);    /* store [R01|R02|R03|R04|R05|R06|R07|R08|R09|R10|R11|R12|R13|R14|R15|R16] */
    _mm_storeu_si128((__m128i *)dstPtrG, px[1]);    /* store [G01|G02|G03|G04|G05|G06|G07|G08|G09|G10|G11|G12|G13|G14|G15|G16] */
    _mm_storeu_si128((__m128i *)dstPtrB, px[2]);    /* store [B01|B02|B03|B04|B05|B06|B07|B08|B09|B10|B11|B12|B13|B14|B15|B16] */
}

inline void rpp_store8_f32_to_f32_avx(Rpp32f *dstPtr, __m256 *p)
{
    _mm256_storeu_ps(dstPtr, p[0]);
}

inline void rpp_load48_u8pln3_to_f32pln3_avx(Rpp8u *srcPtrR, Rpp8u *srcPtrG, Rpp8u *srcPtrB, __m256 *p)
{
    __m128i px[3];

    px[0] = _mm_loadu_si128((__m128i *)srcPtrR);    /* load [R01|R02|R03|R04|R05|R06|R07|R08|R09|R10|R11|R12|R13|R14|R15|R16] */
    px[1] = _mm_loadu_si128((__m128i *)srcPtrG);    /* load [G01|G02|G03|G04|G05|G06|G07|G08|G09|G10|G11|G12|G13|G14|G15|G16] */
    px[2] = _mm_loadu_si128((__m128i *)srcPtrB);    /* load [B01|B02|B03|B04|B05|B06|B07|B08|B09|B10|B11|B12|B13|B14|B15|B16] */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask00To03), _mm_shuffle_epi8(px[0], xmm_pxMask04To07)));    /* Contains R01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask08To11), _mm_shuffle_epi8(px[0], xmm_pxMask12To15)));    /* Contains R09-16 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask00To03), _mm_shuffle_epi8(px[1], xmm_pxMask04To07)));    /* Contains G01-08 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask08To11), _mm_shuffle_epi8(px[1], xmm_pxMask12To15)));    /* Contains G09-16 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask00To03), _mm_shuffle_epi8(px[2], xmm_pxMask04To07)));    /* Contains B01-08 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask08To11), _mm_shuffle_epi8(px[2], xmm_pxMask12To15)));    /* Contains B09-16 */
}

inline void rpp_load8_f16_to_f32_avx(Rpp16f *srcPtr, __m256 *p)
{
    p[0] =  _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr))));
}

inline void rpp_load24_f16pkd3_to_f32pln3_avx(Rpp16f *srcPtr, __m256 *p)
{
    __m128 p128[8];
    p128[0] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr))));
    p128[1] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 3))));
    p128[2] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 6))));
    p128[3] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 9))));
    _MM_TRANSPOSE4_PS(p128[0], p128[1], p128[2], p128[3]);
    p128[4] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 12))));
    p128[5] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 15))));
    p128[6] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 18))));
    p128[7] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 21))));
    _MM_TRANSPOSE4_PS(p128[4], p128[5], p128[6], p128[7]);
    p[0] = _mm256_setr_m128(p128[0], p128[4]);
    p[1] = _mm256_setr_m128(p128[1], p128[5]);
    p[2] = _mm256_setr_m128(p128[2], p128[6]);
}

inline void rpp_load24_f32pkd3_to_f32pln3_avx(Rpp32f *srcPtr, __m256 *p)
{
    __m128 p128[8];
    p128[0] = _mm_loadu_ps(srcPtr);
    p128[1] = _mm_loadu_ps(srcPtr + 3);
    p128[2] = _mm_loadu_ps(srcPtr + 6);
    p128[3] = _mm_loadu_ps(srcPtr + 9);
    _MM_TRANSPOSE4_PS(p128[0], p128[1], p128[2], p128[3]);
    p128[4] = _mm_loadu_ps(srcPtr + 12);
    p128[5] = _mm_loadu_ps(srcPtr + 15);
    p128[6] = _mm_loadu_ps(srcPtr + 18);
    p128[7] = _mm_loadu_ps(srcPtr + 21);
    _MM_TRANSPOSE4_PS(p128[4], p128[5], p128[6], p128[7]);
    p[0] = _mm256_setr_m128(p128[0], p128[4]);
    p[1] = _mm256_setr_m128(p128[1], p128[5]);
    p[2] = _mm256_setr_m128(p128[2], p128[6]);
}

inline void rpp_load24_f16pln3_to_f32pln3_mirror_avx(Rpp16f *srcPtrR, Rpp16f *srcPtrG, Rpp16f *srcPtrB, __m256 *p)
{
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    p[0] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtrR)))); /* loads pixels R01-R08 */
    p[1] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtrG)))); /* loads pixels G01-G08 */
    p[2] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtrB)))); /* loads pixels G01-B08 */

    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask); /* shuffle as R08-R01 */
    p[1] = _mm256_permutevar8x32_ps(p[1], pxMask); /* shuffle as G08-G01 */
    p[2] = _mm256_permutevar8x32_ps(p[2], pxMask); /* shuffle as B08-B01 */
}

inline void rpp_load48_i8pkd3_to_f32pln3_mirror_avx(Rpp8s *srcPtr, __m256 *p)
{
    __m128i px[4];

    px[0] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtr));           /* add I8 conversion param to load [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|R05|G05|B05|R06] - Need RGB 01-04 */
    px[1] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)(srcPtr + 12)));    /* add I8 conversion param to load [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|R09|G09|B09|R10] - Need RGB 05-08 */
    px[2] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)(srcPtr + 24)));    /* add I8 conversion param to load [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|R13|G13|B13|R14] - Need RGB 09-12 */
    px[3] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)(srcPtr + 36)));    /* add I8 conversion param to load [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|R17|G17|B17|R18] - Need RGB 13-16 */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskRMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskRMirror)));    /* Contains R01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskRMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskRMirror)));    /* Contains R09-16 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskGMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskGMirror)));    /* Contains G01-08 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskGMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskGMirror)));    /* Contains G09-16 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskBMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskBMirror)));    /* Contains B01-08 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskBMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskBMirror)));    /* Contains B09-16 */
}

inline void rpp_load24_f32pln3_to_f32pln3_mirror_avx(Rpp32f *srcPtrR, Rpp32f *srcPtrG, Rpp32f *srcPtrB, __m256 *p)
{
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    p[0] = _mm256_loadu_ps(srcPtrR); /* loads pixels R01-R08 */
    p[1] = _mm256_loadu_ps(srcPtrG); /* loads pixels G01-G08 */
    p[2] = _mm256_loadu_ps(srcPtrB); /* loads pixels G01-B08 */

    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask); /* shuffle as R08-R01 */
    p[1] = _mm256_permutevar8x32_ps(p[1], pxMask); /* shuffle as G08-G01 */
    p[2] = _mm256_permutevar8x32_ps(p[2], pxMask); /* shuffle as B08-B01 */
}


inline void rpp_load8_f32_to_f32_avx(Rpp32f *srcPtr, __m256 *p)
{
    p[0] = _mm256_loadu_ps(srcPtr);
}

inline void rpp_load48_i8pln3_to_f32pln3_avx(Rpp8s *srcPtrR, Rpp8s *srcPtrG, Rpp8s *srcPtrB, __m256 *p)
{
    __m128i px[3];

    px[0] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtrR));    /* add I8 conversion param to load [R01|R02|R03|R04|R05|R06|R07|R08|R09|R10|R11|R12|R13|R14|R15|R16] */
    px[1] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtrG));    /* add I8 conversion param to load [G01|G02|G03|G04|G05|G06|G07|G08|G09|G10|G11|G12|G13|G14|G15|G16] */
    px[2] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtrB));    /* add I8 conversion param to load [B01|B02|B03|B04|B05|B06|B07|B08|B09|B10|B11|B12|B13|B14|B15|B16] */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask00To03), _mm_shuffle_epi8(px[0], xmm_pxMask04To07)));    /* Contains R01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask08To11), _mm_shuffle_epi8(px[0], xmm_pxMask12To15)));    /* Contains R09-16 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask00To03), _mm_shuffle_epi8(px[1], xmm_pxMask04To07)));    /* Contains G01-08 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask08To11), _mm_shuffle_epi8(px[1], xmm_pxMask12To15)));    /* Contains G09-16 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask00To03), _mm_shuffle_epi8(px[2], xmm_pxMask04To07)));    /* Contains B01-08 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask08To11), _mm_shuffle_epi8(px[2], xmm_pxMask12To15)));    /* Contains B09-16 */
}

inline void rpp_store8_f32_to_f16_avx(Rpp16f *dstPtr, __m256 *p)
{
    __m128i px128 = _mm256_cvtps_ph(p[0], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    _mm_storeu_si128((__m128i *)dstPtr, px128);
}

inline void rpp_load24_f32pkd3_to_f32pln3_mirror_avx(Rpp32f *srcPtr, __m256 *p)
{
    __m128 p128[8];
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    p128[0] = _mm_loadu_ps(srcPtr); /* loads R01|G01|B01|R02 */
    p128[1] = _mm_loadu_ps(srcPtr + 3); /* loads R02|G02|B02|R03 */
    p128[2] = _mm_loadu_ps(srcPtr + 6); /* loads R03|G03|B03|R04 */
    p128[3] = _mm_loadu_ps(srcPtr + 9); /* loads R04|G04|B04|R05 */
    _MM_TRANSPOSE4_PS(p128[0], p128[1], p128[2], p128[3]); /* Transpose the 4x4 matrix and forms [[R01 R02 R03 R04][B01 B02 B03 B04][G01 G02 G03 G03][R02 R03 R04 R05]] */
    p128[4] = _mm_loadu_ps(srcPtr + 12); /* loads R05|G05|B05|R06 */
    p128[5] = _mm_loadu_ps(srcPtr + 15); /* loads R06|G06|B06|R07 */
    p128[6] = _mm_loadu_ps(srcPtr + 18); /* loads R07|G07|B07|R08 */
    p128[7] = _mm_loadu_ps(srcPtr + 21); /* loads R08|G08|B08|R09 */
    _MM_TRANSPOSE4_PS(p128[4], p128[5], p128[6], p128[7]); /* Transpose the 4x4 matrix and forms [[R05 R06 R07 R08][B05 B06 B07 B08][G05 G06 G07 G08][R06 R07 R08 R09]] */
    p[0] = _mm256_setr_m128(p128[0], p128[4]); /* packs as R01-R08 */
    p[1] = _mm256_setr_m128(p128[1], p128[5]); /* packs as G01-R08 */
    p[2] = _mm256_setr_m128(p128[2], p128[6]); /* packs as B01-R08 */

    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask); /* shuffle as R08-R01 */
    p[1] = _mm256_permutevar8x32_ps(p[1], pxMask); /* shuffle as G08-G01 */
    p[2] = _mm256_permutevar8x32_ps(p[2], pxMask); /* shuffle as B08-B01 */
}

inline void rpp_store24_f32pln3_to_f16pkd3_avx(Rpp16f* dstPtr, __m256* p)
{
    __m128 p128[4];
    p128[0] = _mm256_extractf128_ps(p[0], 0);
    p128[1] = _mm256_extractf128_ps(p[1], 0);
    p128[2] = _mm256_extractf128_ps(p[2], 0);
    _MM_TRANSPOSE4_PS(p128[0], p128[1], p128[2], p128[3]);

    __m128i px128[4];
    px128[0] = _mm_cvtps_ph(p128[0], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[1] = _mm_cvtps_ph(p128[1], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[2] = _mm_cvtps_ph(p128[2], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[3] = _mm_cvtps_ph(p128[3], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    _mm_storeu_si128((__m128i *)dstPtr, px128[0]);
    _mm_storeu_si128((__m128i *)(dstPtr + 3), px128[1]);
    _mm_storeu_si128((__m128i *)(dstPtr + 6), px128[2]);
    _mm_storeu_si128((__m128i *)(dstPtr + 9), px128[3]);

    p128[0] = _mm256_extractf128_ps(p[0], 1);
    p128[1] = _mm256_extractf128_ps(p[1], 1);
    p128[2] = _mm256_extractf128_ps(p[2], 1);
    _MM_TRANSPOSE4_PS(p128[0], p128[1], p128[2], p128[3]);

    px128[0] = _mm_cvtps_ph(p128[0], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[1] = _mm_cvtps_ph(p128[1], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[2] = _mm_cvtps_ph(p128[2], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[3] = _mm_cvtps_ph(p128[3], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    _mm_storeu_si128((__m128i *)(dstPtr + 12), px128[0]);
    _mm_storeu_si128((__m128i *)(dstPtr + 15), px128[1]);
    _mm_storeu_si128((__m128i *)(dstPtr + 18), px128[2]);
    _mm_storeu_si128((__m128i *)(dstPtr + 21), px128[3]);
}

inline void rpp_store24_f32pln3_to_f16pln3_avx(Rpp16f* dstRPtr, Rpp16f* dstGPtr, Rpp16f* dstBPtr, __m256* p)
{
    __m128i px128[3];
    px128[0] = _mm256_cvtps_ph(p[0], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[1] = _mm256_cvtps_ph(p[1], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    px128[2] = _mm256_cvtps_ph(p[2], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    _mm_storeu_si128((__m128i *)dstRPtr, px128[0]);
    _mm_storeu_si128((__m128i *)dstGPtr, px128[1]);
    _mm_storeu_si128((__m128i *)dstBPtr, px128[2]);
}

inline void rpp_store48_f32pln3_to_u8pkd3_avx(Rpp8u *dstPtr, __m256 *p)
{
    __m256i pxCvt[3];
    __m128i px[5];
    __m128i pxMask = _mm_setr_epi8(0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12, 13, 14, 15);

    pxCvt[0] = _mm256_cvtps_epi32(p[0]);    /* convert to int32 for R01-08 */
    pxCvt[1] = _mm256_cvtps_epi32(p[2]);    /* convert to int32 for G01-08 */
    pxCvt[2] = _mm256_cvtps_epi32(p[4]);    /* convert to int32 for B01-08 */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 0), _mm256_extracti128_si256(pxCvt[1], 0));    /* pack pixels 0-7 as R01-04|G01-04 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 0), xmm_px0);    /* pack pixels 8-15 as B01-04|X01-04 */
    px[0] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R01|R02|R03|R04|G01|G02|G03|G04|B01|B02|B03|B04|00|00|00|00] */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 1), _mm256_extracti128_si256(pxCvt[1], 1));    /* pack pixels 0-7 as R05-08|G05-08 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 1), xmm_px0);    /* pack pixels 8-15 as B05-08|X05-08 */
    px[1] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R05|R06|R07|R08|G05|G06|G07|G08|B05|B06|B07|B08|00|00|00|00] */
    pxCvt[0] = _mm256_cvtps_epi32(p[1]);    /* convert to int32 for R09-16 */
    pxCvt[1] = _mm256_cvtps_epi32(p[3]);    /* convert to int32 for G09-16 */
    pxCvt[2] = _mm256_cvtps_epi32(p[5]);    /* convert to int32 for B09-16 */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 0), _mm256_extracti128_si256(pxCvt[1], 0));    /* pack pixels 0-7 as R09-12|G09-12 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 0), xmm_px0);    /* pack pixels 8-15 as B09-12|X09-12 */
    px[2] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R09|R10|R11|R12|G09|G10|G11|G12|B09|B10|B11|B12|00|00|00|00] */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 1), _mm256_extracti128_si256(pxCvt[1], 1));    /* pack pixels 0-7 as R13-16|G13-16 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 1), xmm_px0);    /* pack pixels 8-15 as B13-16|X13-16 */
    px[3] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R13|R14|R15|R16|G13|G14|G15|G16|B13|B14|B15|B16|00|00|00|00] */
    px[0] = _mm_shuffle_epi8(px[0], pxMask);    /* shuffle to get [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|00|00|00|00] */
    px[1] = _mm_shuffle_epi8(px[1], pxMask);    /* shuffle to get [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|00|00|00|00] */
    px[2] = _mm_shuffle_epi8(px[2], pxMask);    /* shuffle to get [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|00|00|00|00] */
    px[3] = _mm_shuffle_epi8(px[3], pxMask);    /* shuffle to get [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|00|00|00|00] */
    _mm_storeu_si128((__m128i *)dstPtr, px[0]);           /* store [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|00|00|00|00] */
    _mm_storeu_si128((__m128i *)(dstPtr + 12), px[1]);    /* store [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|00|00|00|00] */
    _mm_storeu_si128((__m128i *)(dstPtr + 24), px[2]);    /* store [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|00|00|00|00] */
    _mm_storeu_si128((__m128i *)(dstPtr + 36), px[3]);    /* store [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|00|00|00|00] */
}

inline void rpp_store16_f32_to_u8_avx(Rpp8u *dstPtr, __m256 *p)
{
    __m256i pxCvt;
    __m128i px[3];
    pxCvt = _mm256_cvtps_epi32(p[0]);
    px[1] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for R */
    pxCvt = _mm256_cvtps_epi32(p[1]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for R */
    px[0] = _mm_packus_epi16(px[1], px[2]);    /* pack pixels 0-15 */
    _mm_storeu_si128((__m128i *)dstPtr, px[0]);
}

inline void rpp_load48_i8pln3_to_f32pln3_mirror_avx(Rpp8s *srcPtrR, Rpp8s *srcPtrG, Rpp8s *srcPtrB, __m256 *p)
{
    __m128i px[3];

    px[0] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtrR));    /* add I8 conversion param to load [R01|R02|R03|R04|R05|R06|R07|R08|R09|R10|R11|R12|R13|R14|R15|R16] */
    px[1] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtrG));    /* add I8 conversion param to load [G01|G02|G03|G04|G05|G06|G07|G08|G09|G10|G11|G12|G13|G14|G15|G16] */
    px[2] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtrB));    /* add I8 conversion param to load [B01|B02|B03|B04|B05|B06|B07|B08|B09|B10|B11|B12|B13|B14|B15|B16] */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask15To12), _mm_shuffle_epi8(px[0], xmm_pxMask11To08)));    /* Contains R01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask07To04), _mm_shuffle_epi8(px[0], xmm_pxMask03To00)));    /* Contains R09-16 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask15To12), _mm_shuffle_epi8(px[1], xmm_pxMask11To08)));    /* Contains G01-08 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask07To04), _mm_shuffle_epi8(px[1], xmm_pxMask03To00)));    /* Contains G09-16 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask15To12), _mm_shuffle_epi8(px[2], xmm_pxMask11To08)));    /* Contains B01-08 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask07To04), _mm_shuffle_epi8(px[2], xmm_pxMask03To00)));    /* Contains B09-16 */
}

inline void rpp_load8_f32_to_f32_mirror_avx(Rpp32f *srcPtr, __m256 *p)
{
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    p[0] = _mm256_loadu_ps(srcPtr);
    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask); /* shuffle as R08-R01 */
}

inline void rpp_load24_f32pln3_to_f32pln3_avx(Rpp32f *srcPtrR, Rpp32f *srcPtrG, Rpp32f *srcPtrB, __m256 *p)
{
    p[0] = _mm256_loadu_ps(srcPtrR);
    p[1] = _mm256_loadu_ps(srcPtrG);
    p[2] = _mm256_loadu_ps(srcPtrB);
}

inline void rpp_store24_f32pln3_to_f32pln3_avx(Rpp32f *dstPtrR, Rpp32f *dstPtrG, Rpp32f *dstPtrB, __m256 *p)
{
    _mm256_storeu_ps(dstPtrR, p[0]);
    _mm256_storeu_ps(dstPtrG, p[1]);
    _mm256_storeu_ps(dstPtrB, p[2]);
}

inline void rpp_load24_f16pln3_to_f32pln3_avx(Rpp16f *srcPtrR, Rpp16f *srcPtrG, Rpp16f *srcPtrB, __m256 *p)
{
    p[0] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtrR))));
    p[1] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtrG))));
    p[2] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtrB))));
}

inline void rpp_store48_f32pln3_to_i8pln3_avx(Rpp8s *dstPtrR, Rpp8s *dstPtrG, Rpp8s *dstPtrB, __m256 *p)
{
    __m256i pxCvt;
    __m128i px[4];

    pxCvt = _mm256_cvtps_epi32(p[0]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for R */
    pxCvt = _mm256_cvtps_epi32(p[1]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for R */
    px[0] = _mm_packus_epi16(px[2], px[3]);    /* pack pixels 0-15 for R */
    pxCvt = _mm256_cvtps_epi32(p[2]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for G */
    pxCvt = _mm256_cvtps_epi32(p[3]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for G */
    px[1] = _mm_packus_epi16(px[2], px[3]);    /* pack pixels 0-15 for G */
    pxCvt = _mm256_cvtps_epi32(p[4]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for B */
    pxCvt = _mm256_cvtps_epi32(p[5]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for B */
    px[2] = _mm_packus_epi16(px[2], px[3]);    /* pack pixels 0-15 for B */
    px[0] = _mm_sub_epi8(px[0], xmm_pxConvertI8);    /* convert back to i8 for px0 store */
    px[1] = _mm_sub_epi8(px[1], xmm_pxConvertI8);    /* convert back to i8 for px1 store */
    px[2] = _mm_sub_epi8(px[2], xmm_pxConvertI8);    /* convert back to i8 for px2 store */
    _mm_storeu_si128((__m128i *)dstPtrR, px[0]);    /* store [R01|R02|R03|R04|R05|R06|R07|R08|R09|R10|R11|R12|R13|R14|R15|R16] */
    _mm_storeu_si128((__m128i *)dstPtrG, px[1]);    /* store [G01|G02|G03|G04|G05|G06|G07|G08|G09|G10|G11|G12|G13|G14|G15|G16] */
    _mm_storeu_si128((__m128i *)dstPtrB, px[2]);    /* store [B01|B02|B03|B04|B05|B06|B07|B08|B09|B10|B11|B12|B13|B14|B15|B16] */
}

inline void rpp_load24_f16pkd3_to_f32pln3_mirror_avx(Rpp16f *srcPtr, __m256 *p)
{
    __m128 p128[8];
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    // Usage of SSE to load values instead of AVX to avoid negative performance effects of cross lane shuffling
    p128[0] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr)))); /* loads R01|G01|B01|R02 */
    p128[1] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 3)))); /* loads R02|G02|B02|R03 */
    p128[2] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 6)))); /* loads R03|G03|B03|R04 */
    p128[3] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 9)))); /* loads R04|G04|B04|R05 */
    _MM_TRANSPOSE4_PS(p128[0], p128[1], p128[2], p128[3]); /* Transpose the 4x4 matrix and forms [[R01 R02 R03 R04][B01 B02 B03 B04][G01 G02 G03 G04][R02 R03 R04 R05]] */
    p128[4] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 12)))); /* loads R05|G05|B05|R06 */
    p128[5] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 15)))); /* loads R06|G06|B06|R07 */
    p128[6] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 18)))); /* loads R07|G07|B07|R08 */
    p128[7] = _mm_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr + 21)))); /* loads R08|G08|B08|R09 */
    _MM_TRANSPOSE4_PS(p128[4], p128[5], p128[6], p128[7]); /* Transpose the 4x4 matrix and forms [[R05 R06 R07 R08][B05 B06 B07 B08][G05 G06 G07 G08][R06 R07 R08 R09]] */
    p[0] = _mm256_setr_m128(p128[0], p128[4]); /* packs as R01-R08 */
    p[1] = _mm256_setr_m128(p128[1], p128[5]); /* packs as G01-G08 */
    p[2] = _mm256_setr_m128(p128[2], p128[6]); /* packs as B01-B08 */

    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask); /* shuffle as R08-R01 */
    p[1] = _mm256_permutevar8x32_ps(p[1], pxMask); /* shuffle as G08-G01 */
    p[2] = _mm256_permutevar8x32_ps(p[2], pxMask); /* shuffle as B08-B01 */
}

inline void rpp_store48_f32pln3_to_i8pkd3_avx(Rpp8s *dstPtr, __m256 *p)
{
    __m256i pxCvt[3];
    __m128i px[5];
    __m128i pxMask = _mm_setr_epi8(0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12, 13, 14, 15);

    pxCvt[0] = _mm256_cvtps_epi32(p[0]);    /* convert to int32 for R01-08 */
    pxCvt[1] = _mm256_cvtps_epi32(p[2]);    /* convert to int32 for G01-08 */
    pxCvt[2] = _mm256_cvtps_epi32(p[4]);    /* convert to int32 for B01-08 */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 0), _mm256_extracti128_si256(pxCvt[1], 0));    /* pack pixels 0-7 as R01-04|G01-04 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 0), xmm_px0);    /* pack pixels 8-15 as B01-04|X01-04 */
    px[0] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R01|R02|R03|R04|G01|G02|G03|G04|B01|B02|B03|B04|00|00|00|00] */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 1), _mm256_extracti128_si256(pxCvt[1], 1));    /* pack pixels 0-7 as R05-08|G05-08 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 1), xmm_px0);    /* pack pixels 8-15 as B05-08|X05-08 */
    px[1] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R05|R06|R07|R08|G05|G06|G07|G08|B05|B06|B07|B08|00|00|00|00] */
    pxCvt[0] = _mm256_cvtps_epi32(p[1]);    /* convert to int32 for R09-16 */
    pxCvt[1] = _mm256_cvtps_epi32(p[3]);    /* convert to int32 for G09-16 */
    pxCvt[2] = _mm256_cvtps_epi32(p[5]);    /* convert to int32 for B09-16 */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 0), _mm256_extracti128_si256(pxCvt[1], 0));    /* pack pixels 0-7 as R09-12|G09-12 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 0), xmm_px0);    /* pack pixels 8-15 as B09-12|X09-12 */
    px[2] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R09|R10|R11|R12|G09|G10|G11|G12|B09|B10|B11|B12|00|00|00|00] */
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 1), _mm256_extracti128_si256(pxCvt[1], 1));    /* pack pixels 0-7 as R13-16|G13-16 */
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 1), xmm_px0);    /* pack pixels 8-15 as B13-16|X13-16 */
    px[3] = _mm_packus_epi16(px[3], px[4]);    /* pack pixels 0-15 as [R13|R14|R15|R16|G13|G14|G15|G16|B13|B14|B15|B16|00|00|00|00] */
    px[0] = _mm_sub_epi8(px[0], xmm_pxConvertI8);    /* convert back to i8 for px0 store */
    px[1] = _mm_sub_epi8(px[1], xmm_pxConvertI8);    /* convert back to i8 for px1 store */
    px[2] = _mm_sub_epi8(px[2], xmm_pxConvertI8);    /* convert back to i8 for px2 store */
    px[3] = _mm_sub_epi8(px[3], xmm_pxConvertI8);    /* convert back to i8 for px3 store */
    px[0] = _mm_shuffle_epi8(px[0], pxMask);    /* shuffle to get [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|00|00|00|00] */
    px[1] = _mm_shuffle_epi8(px[1], pxMask);    /* shuffle to get [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|00|00|00|00] */
    px[2] = _mm_shuffle_epi8(px[2], pxMask);    /* shuffle to get [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|00|00|00|00] */
    px[3] = _mm_shuffle_epi8(px[3], pxMask);    /* shuffle to get [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|00|00|00|00] */
    _mm_storeu_si128((__m128i *)dstPtr, px[0]);           /* store [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|00|00|00|00] */
    _mm_storeu_si128((__m128i *)(dstPtr + 12), px[1]);    /* store [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|00|00|00|00] */
    _mm_storeu_si128((__m128i *)(dstPtr + 24), px[2]);    /* store [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|00|00|00|00] */
    _mm_storeu_si128((__m128i *)(dstPtr + 36), px[3]);    /* store [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|00|00|00|00] */
}

inline void rpp_store16_f32_to_i8_avx(Rpp8s *dstPtr, __m256 *p)
{
    __m256i pxCvt;
    __m128i px[3];
    pxCvt = _mm256_cvtps_epi32(p[0]);
    px[1] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 0-7 for R */
    pxCvt = _mm256_cvtps_epi32(p[1]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));    /* pack pixels 8-15 for R */
    px[0] = _mm_packus_epi16(px[1], px[2]);    /* pack pixels 0-15 */
    px[0] = _mm_sub_epi8(px[0], xmm_pxConvertI8);    /* convert back to i8 for px0 store */
    _mm_storeu_si128((__m128i *)dstPtr, px[0]);
}

inline void rpp_load48_i8pkd3_to_f32pln3_avx(Rpp8s *srcPtr, __m256 *p)
{
    __m128i px[4];

    px[0] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtr));           /* add I8 conversion param to load [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|R05|G05|B05|R06] - Need RGB 01-04 */
    px[1] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)(srcPtr + 12)));    /* add I8 conversion param to load [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|R09|G09|B09|R10] - Need RGB 05-08 */
    px[2] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)(srcPtr + 24)));    /* add I8 conversion param to load [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|R13|G13|B13|R14] - Need RGB 09-12 */
    px[3] = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)(srcPtr + 36)));    /* add I8 conversion param to load [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|R17|G17|B17|R18] - Need RGB 13-16 */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskR), _mm_shuffle_epi8(px[1], xmm_pxMaskR)));    /* Contains R01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskR), _mm_shuffle_epi8(px[3], xmm_pxMaskR)));    /* Contains R09-16 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskG), _mm_shuffle_epi8(px[1], xmm_pxMaskG)));    /* Contains G01-08 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskG), _mm_shuffle_epi8(px[3], xmm_pxMaskG)));    /* Contains G09-16 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskB), _mm_shuffle_epi8(px[1], xmm_pxMaskB)));    /* Contains B01-08 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskB), _mm_shuffle_epi8(px[3], xmm_pxMaskB)));    /* Contains B09-16 */
}

inline void rpp_store24_f32pln3_to_f32pkd3_avx(Rpp32f *dstPtr, __m256 *p)
{
    __m256 pTemp[4], pRow[4];
    pTemp[0] = _mm256_shuffle_ps(p[0], p[1], 0x44); /* shuffle to get R01|R02|G01|G02|R05|R06|G05|G06 */
    pTemp[2] = _mm256_shuffle_ps(p[0], p[1], 0xEE); /* shuffle to get R03|R04|G03|G04|R07|R08|G07|G08 */
    pTemp[1] = _mm256_shuffle_ps(p[2], avx_p0, 0x44); /* shuffle to get B01|B02|00|00|B05|B06|00|00 */
    pTemp[3] = _mm256_shuffle_ps(p[2], avx_p0, 0xEE); /* shuffle to get B03|B04|00|00|B07|B08|00|00 */
    pRow[0] = _mm256_shuffle_ps(pTemp[0], pTemp[1], 0x88); /* shuffle to get R01|G01|B01|00|R05|G05|B05|00 */
    pRow[1] = _mm256_shuffle_ps(pTemp[0], pTemp[1], 0xDD); /* shuffle to get R02|G02|B02|00|R06|G06|B05|00 */
    pRow[2] = _mm256_shuffle_ps(pTemp[2], pTemp[3], 0x88); /* shuffle to get R03|G03|B03|00|R07|G07|B05|00 */
    pRow[3] = _mm256_shuffle_ps(pTemp[2], pTemp[3], 0xDD); /* shuffle to get R04|G04|B04|00|R08|G08|B05|00 */

    __m128 p128[4];
    p128[1] = _mm256_castps256_ps128(pRow[1]); /* get R01|G01|B01|00 */
    p128[2] = _mm256_castps256_ps128(pRow[2]); /* get R02|G02|B02|00 */
    p128[3] = _mm256_castps256_ps128(pRow[3]); /* get R03|G03|B03|00 */
    p128[0] = _mm256_castps256_ps128(pRow[0]); /* get R04|G04|B04|00 */
    _mm_storeu_ps(dstPtr, p128[0]);
    _mm_storeu_ps(dstPtr + 3, p128[1]);
    _mm_storeu_ps(dstPtr + 6, p128[2]);
    _mm_storeu_ps(dstPtr + 9, p128[3]);

    p128[0] = _mm256_extractf128_ps(pRow[0], 1); /* get R05|G05|B05|00 */
    p128[1] = _mm256_extractf128_ps(pRow[1], 1); /* get R06|G06|B06|00 */
    p128[2] = _mm256_extractf128_ps(pRow[2], 1); /* get R07|G07|B07|00 */
    p128[3] = _mm256_extractf128_ps(pRow[3], 1); /* get R08|G08|B08|00 */
    _mm_storeu_ps(dstPtr + 12, p128[0]);
    _mm_storeu_ps(dstPtr + 15, p128[1]);
    _mm_storeu_ps(dstPtr + 18, p128[2]);
    _mm_storeu_ps(dstPtr + 21, p128[3]);
}
inline void rpp_load16_i8_to_f32_avx(Rpp8s *srcPtr, __m256 *p)
{
    __m128i px;
    px = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtr));    /* add I8 conversion param to load */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask00To03), _mm_shuffle_epi8(px, xmm_pxMask04To07)));    /* Contains pixels 01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask08To11), _mm_shuffle_epi8(px, xmm_pxMask12To15)));    /* Contains pixels 09-16 */
}

inline void rpp_load8_f16_to_f32_mirror_avx(Rpp16f *srcPtr, __m256 *p)
{
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    p[0] = _mm256_cvtph_ps(_mm_castps_si128(_mm_loadu_ps(reinterpret_cast<Rpp32f *>(srcPtr))));
    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask); /* shuffle as R08-R01 */
}
inline void rpp_load48_u8pkd3_to_f32pln3_avx(Rpp8u *srcPtr, __m256 *p)
{
    __m128i px[4];

    px[0] = _mm_loadu_si128((__m128i *)srcPtr);           /* load [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|R05|G05|B05|R06] - Need RGB 01-04 */
    px[1] = _mm_loadu_si128((__m128i *)(srcPtr + 12));    /* load [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|R09|G09|B09|R10] - Need RGB 05-08 */
    px[2] = _mm_loadu_si128((__m128i *)(srcPtr + 24));    /* load [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|R13|G13|B13|R14] - Need RGB 09-12 */
    px[3] = _mm_loadu_si128((__m128i *)(srcPtr + 36));    /* load [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|R17|G17|B17|R18] - Need RGB 13-16 */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskR), _mm_shuffle_epi8(px[1], xmm_pxMaskR)));    /* Contains R01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskR), _mm_shuffle_epi8(px[3], xmm_pxMaskR)));    /* Contains R09-16 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskG), _mm_shuffle_epi8(px[1], xmm_pxMaskG)));    /* Contains G01-08 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskG), _mm_shuffle_epi8(px[3], xmm_pxMaskG)));    /* Contains G09-16 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskB), _mm_shuffle_epi8(px[1], xmm_pxMaskB)));    /* Contains B01-08 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskB), _mm_shuffle_epi8(px[3], xmm_pxMaskB)));    /* Contains B09-16 */
}

inline void rpp_load16_i8_to_f32_mirror_avx(Rpp8s *srcPtr, __m256 *p)
{
    __m128i px;
    px = _mm_add_epi8(xmm_pxConvertI8, _mm_loadu_si128((__m128i *)srcPtr));    /* add I8 conversion param to load */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask15To12), _mm_shuffle_epi8(px, xmm_pxMask11To08)));    /* Contains pixels 01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask07To04), _mm_shuffle_epi8(px, xmm_pxMask03To00)));    /* Contains pixels 09-16 */
}

inline void rpp_load16_u8_to_f32_avx(Rpp8u *srcPtr, __m256 *p)
{
    __m128i px;
    px = _mm_loadu_si128((__m128i *)srcPtr);
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask00To03), _mm_shuffle_epi8(px, xmm_pxMask04To07)));    /* Contains pixels 01-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask08To11), _mm_shuffle_epi8(px, xmm_pxMask12To15)));    /* Contains pixels 09-16 */
}

inline void rpp_load48_u8pln3_to_f32pln3_mirror_avx(Rpp8u *srcPtrR, Rpp8u *srcPtrG, Rpp8u *srcPtrB, __m256 *p)
{
    __m128i px[3];

    px[0] = _mm_loadu_si128((__m128i *)srcPtrR);    /* load [R01|R02|R03|R04|R05|R06|R07|R08|R09|R10|R11|R12|R13|R14|R15|R16] */
    px[1] = _mm_loadu_si128((__m128i *)srcPtrG);    /* load [G01|G02|G03|G04|G05|G06|G07|G08|G09|G10|G11|G12|G13|G14|G15|G16] */
    px[2] = _mm_loadu_si128((__m128i *)srcPtrB);    /* load [B01|B02|B03|B04|B05|B06|B07|B08|B09|B10|B11|B12|B13|B14|B15|B16] */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask15To12), _mm_shuffle_epi8(px[0], xmm_pxMask11To08)));    /* Contains R16-09 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask07To04), _mm_shuffle_epi8(px[0], xmm_pxMask03To00)));    /* Contains R01-08 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask15To12), _mm_shuffle_epi8(px[1], xmm_pxMask11To08)));    /* Contains G16-09 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask07To04), _mm_shuffle_epi8(px[1], xmm_pxMask03To00)));    /* Contains G01-08 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask15To12), _mm_shuffle_epi8(px[2], xmm_pxMask11To08)));    /* Contains B16-09 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask07To04), _mm_shuffle_epi8(px[2], xmm_pxMask03To00)));    /* Contains B01-08 */
}

inline void rpp_load48_u8pkd3_to_f32pln3_mirror_avx(Rpp8u *srcPtr, __m256 *p)
{
    __m128i px[4];

    px[0] = _mm_loadu_si128((__m128i *)srcPtr);           /* load [R01|G01|B01|R02|G02|B02|R03|G03|B03|R04|G04|B04|R05|G05|B05|R06] - Need RGB 01-04 */
    px[1] = _mm_loadu_si128((__m128i *)(srcPtr + 12));    /* load [R05|G05|B05|R06|G06|B06|R07|G07|B07|R08|G08|B08|R09|G09|B09|R10] - Need RGB 05-08 */
    px[2] = _mm_loadu_si128((__m128i *)(srcPtr + 24));    /* load [R09|G09|B09|R10|G10|B10|R11|G11|B11|R12|G12|B12|R13|G13|B13|R14] - Need RGB 09-12 */
    px[3] = _mm_loadu_si128((__m128i *)(srcPtr + 36));    /* load [R13|G13|B13|R14|G14|B14|R15|G15|B15|R16|G16|B16|R17|G17|B17|R18] - Need RGB 13-16 */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskRMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskRMirror)));    /* Contains R16-09 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskRMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskRMirror)));    /* Contains R01-08 */
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskGMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskGMirror)));    /* Contains G16-09 */
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskGMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskGMirror)));    /* Contains G01-08 */
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskBMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskBMirror)));    /* Contains B16-09 */
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskBMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskBMirror)));    /* Contains B01-08 */
}

inline void rpp_load16_u8_to_f32_mirror_avx(Rpp8u *srcPtr, __m256 *p)
{
    __m128i px;
    px = _mm_loadu_si128((__m128i *)srcPtr);    /* load pixels 0-15 */
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask15To12), _mm_shuffle_epi8(px, xmm_pxMask11To08)));    /* Contains pixels 15-08 */
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask07To04), _mm_shuffle_epi8(px, xmm_pxMask03To00)));    /* Contains pixels 7-0 */
}

RppStatus flip_u8_u8_host(Rpp8u *srcPtr,
                          RpptDescPtr srcDescPtr,
                          Rpp8u *dstPtr,
                          RpptDescPtr dstDescPtr,
                          Rpp32u horizontalFlag,
                          Rpp32u verticalFlag,
                          RpptROIPtr roiPtr,
                          RpptRoiType roiType,
                          RppLayoutParams layoutParams)
{
    // RpptROI roiDefault = {0, 0, (Rpp32s)srcDescPtr->w, (Rpp32s)srcDescPtr->h};
    // RpptROI roi;
    // compute_roi_validation_host(roiPtr, &roi, &roiDefault, roiType);

   // Use the pointer passed in the argument
    Rpp32u bufferLength = roiPtr->xywhROI.roiWidth * layoutParams.bufferMultiplier;
    Rpp8u *srcPtrChannel, *dstPtrChannel;
    dstPtrChannel = dstPtr;

    Rpp32u alignedLength = (bufferLength / 48) * 48;
    Rpp32u vectorIncrement = 48;
    Rpp32u vectorIncrementPerChannel = 16;

    //Initialize hFactor, vFactor and hStrideSrcIncrement with default values (used for getting src pointer location)
    Rpp32u hFactor = roiPtr->xywhROI.xy.x * layoutParams.bufferMultiplier;
    Rpp32u vFactor = roiPtr->xywhROI.xy.y * srcDescPtr->strides.hStride;
    Rpp32s hStrideSrcIncrement = srcDescPtr->strides.hStride;

    //Initialize load functions with default values
    auto load48FnPkdPln = &rpp_load48_u8pkd3_to_f32pln3_avx;
    auto load48FnPlnPln = &rpp_load48_u8pln3_to_f32pln3_avx;
    auto load16Fn = &rpp_load16_u8_to_f32_avx;

    //Update the load functions, hFactor, vFactor and hStrideSrcIncrement based on the flags enabled
    if(horizontalFlag == 1)
    {
        hFactor += (roiPtr->xywhROI.roiWidth - vectorIncrementPerChannel) * layoutParams.bufferMultiplier;
        load48FnPkdPln = &rpp_load48_u8pkd3_to_f32pln3_mirror_avx;
        load48FnPlnPln = &rpp_load48_u8pln3_to_f32pln3_mirror_avx;
        load16Fn = &rpp_load16_u8_to_f32_mirror_avx;
    }
    if(verticalFlag == 1)
    {
        vFactor += (roiPtr->xywhROI.roiHeight - 1) * srcDescPtr->strides.hStride;
        hStrideSrcIncrement = -srcDescPtr->strides.hStride;
    }
    srcPtrChannel = srcPtr + vFactor + hFactor;

    //Compute constant increment, Decrement factors used in source pointer updation
    Rpp32s srcPtrIncrement = (horizontalFlag)? -vectorIncrement : vectorIncrement;
    Rpp32u hFlipFactor = (vectorIncrement - 3) * horizontalFlag;
    Rpp32s srcPtrIncrementPerChannel = (horizontalFlag)? -vectorIncrementPerChannel : vectorIncrementPerChannel;
    Rpp32u hFlipFactorPerChannel = (vectorIncrementPerChannel - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerRGB = (horizontalFlag) ? -3 : 3;
    Rpp32s srcPtrIncrementPerPixel = (horizontalFlag) ? -1 : 1;

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW and  horizontalflag = 0 and verticalflag = 0)
    if (!(horizontalFlag | verticalFlag) && (srcDescPtr->layout == dstDescPtr->layout))
    {
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp8u *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                memcpy(dstPtrRow, srcPtrRow, bufferLength);
                srcPtrRow += srcDescPtr->strides.hStride;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    // flip with fused output-layout toggle (NHWC -> NCHW)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NCHW))
    {
        Rpp8u *srcPtrRow, *dstPtrRowR, *dstPtrRowG, *dstPtrRowB;
        srcPtrRow = srcPtrChannel;
        dstPtrRowR = dstPtrChannel;
        dstPtrRowG = dstPtrRowR + dstDescPtr->strides.cStride;
        dstPtrRowB = dstPtrRowG + dstDescPtr->strides.cStride;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp8u *srcPtrTemp, *dstPtrTempR, *dstPtrTempG, *dstPtrTempB;
            srcPtrTemp = srcPtrRow;
            dstPtrTempR = dstPtrRowR;
            dstPtrTempG = dstPtrRowG;
            dstPtrTempB = dstPtrRowB;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[6];

                load48FnPkdPln(srcPtrTemp, p);     // simd loads
                rpp_store48_f32pln3_to_u8pln3_avx(dstPtrTempR, dstPtrTempG, dstPtrTempB, p);    // simd stores

                srcPtrTemp += srcPtrIncrement;
                dstPtrTempR += vectorIncrementPerChannel;
                dstPtrTempG += vectorIncrementPerChannel;
                dstPtrTempB += vectorIncrementPerChannel;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                *dstPtrTempR = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[0]));
                *dstPtrTempG = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[1]));
                *dstPtrTempB = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[2]));

                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTempR++;
                dstPtrTempG++;
                dstPtrTempB++;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRowR += dstDescPtr->strides.hStride;
            dstPtrRowG += dstDescPtr->strides.hStride;
            dstPtrRowB += dstDescPtr->strides.hStride;
        }
    }

    // flip with fused output-layout toggle (NCHW -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NCHW) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp8u *srcPtrRowR, *srcPtrRowG, *srcPtrRowB, *dstPtrRow;
        srcPtrRowR = srcPtrChannel;
        srcPtrRowG = srcPtrRowR + srcDescPtr->strides.cStride;
        srcPtrRowB = srcPtrRowG + srcDescPtr->strides.cStride;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp8u *srcPtrTempR, *srcPtrTempG, *srcPtrTempB, *dstPtrTemp;
            srcPtrTempR = srcPtrRowR;
            srcPtrTempG = srcPtrRowG;
            srcPtrTempB = srcPtrRowB;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
            {
                __m256 p[6];

                load48FnPlnPln(srcPtrTempR, srcPtrTempG, srcPtrTempB, p);    // simd loads
                rpp_store48_f32pln3_to_u8pkd3_avx(dstPtrTemp, p);    // simd stores

                srcPtrTempR += srcPtrIncrementPerChannel;
                srcPtrTempG += srcPtrIncrementPerChannel;
                srcPtrTempB += srcPtrIncrementPerChannel;
                dstPtrTemp += vectorIncrement;
            }

            srcPtrTempR += hFlipFactorPerChannel;
            srcPtrTempG += hFlipFactorPerChannel;
            srcPtrTempB += hFlipFactorPerChannel;

            for (; vectorLoopCount < bufferLength; vectorLoopCount++)
            {
                dstPtrTemp[0] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTempR));
                dstPtrTemp[1] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTempG));
                dstPtrTemp[2] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTempB));

                srcPtrTempR += srcPtrIncrementPerPixel;
                srcPtrTempG += srcPtrIncrementPerPixel;
                srcPtrTempB += srcPtrIncrementPerPixel;
                dstPtrTemp += 3;
            }

            srcPtrRowR += hStrideSrcIncrement;;
            srcPtrRowG += hStrideSrcIncrement;
            srcPtrRowB += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp8u *srcPtrRow, *dstPtrRow;
        srcPtrRow = srcPtrChannel;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp8u *srcPtrTemp, *dstPtrTemp;
            srcPtrTemp = srcPtrRow;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[6];
                load48FnPkdPln(srcPtrTemp, p);    // simd loads
                rpp_store48_f32pln3_to_u8pkd3_avx(dstPtrTemp, p);    // simd stores
                srcPtrTemp += srcPtrIncrement;
                dstPtrTemp += vectorIncrement;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                dstPtrTemp[0] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[0]));
                dstPtrTemp[1] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[1]));
                dstPtrTemp[2] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[2]));
                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTemp += 3;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW)
    else
    {
        Rpp32u alignedLength = (bufferLength / 16) * 16;
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp8u *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                Rpp8u *srcPtrTemp, *dstPtrTemp;
                srcPtrTemp = srcPtrRow;
                dstPtrTemp = dstPtrRow;

                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
                {
                    __m256 p[2];
                    load16Fn(srcPtrTemp, p);    // simd loads
                    rpp_store16_f32_to_u8_avx(dstPtrTemp, p);    // simd stores
                    srcPtrTemp += srcPtrIncrementPerChannel;
                    dstPtrTemp += vectorIncrementPerChannel;
                }
                srcPtrTemp += hFlipFactorPerChannel;
                for (; vectorLoopCount < bufferLength; vectorLoopCount++)
                {
                    *dstPtrTemp = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTemp));
                    srcPtrTemp += srcPtrIncrementPerPixel;
                    dstPtrTemp++;
                }

                srcPtrRow += hStrideSrcIncrement;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    return RPP_SUCCESS;
}

RppStatus flip_f32_f32_host(Rpp32f *srcPtr,
                            RpptDescPtr srcDescPtr,
                            Rpp32f *dstPtr,
                            RpptDescPtr dstDescPtr,
                            Rpp32u horizontalFlag,
                            Rpp32u verticalFlag,
                            RpptROIPtr roiPtr,
                            RpptRoiType roiType,
                            RppLayoutParams layoutParams)
{
    Rpp32u bufferLength = roiPtr->xywhROI.roiWidth * layoutParams.bufferMultiplier;
    Rpp32f *srcPtrChannel, *dstPtrChannel;
    dstPtrChannel = dstPtr;

    Rpp32u alignedLength = (bufferLength / 24) * 24;
    Rpp32u vectorIncrement = 24;
    Rpp32u vectorIncrementPerChannel = 8;

    //Initialize hFactor, vFactor and hStrideSrcIncrement with default values (used for getting src pointer location)
    Rpp32u hFactor = roiPtr->xywhROI.xy.x * layoutParams.bufferMultiplier;
    Rpp32u vFactor = roiPtr->xywhROI.xy.y * srcDescPtr->strides.hStride;
    Rpp32s hStrideSrcIncrement = srcDescPtr->strides.hStride;

    // Initialize load functions with default values
    auto load24FnPkdPln = &rpp_load24_f32pkd3_to_f32pln3_avx;
    auto load24FnPlnPln = &rpp_load24_f32pln3_to_f32pln3_avx;
    auto load8Fn = &rpp_load8_f32_to_f32_avx;

    //Update the load functions, hFactor, vFactor and hStrideSrcIncrement based on the flags enabled
    if(horizontalFlag == 1)
    {
        hFactor += (roiPtr->xywhROI.roiWidth - vectorIncrementPerChannel) * layoutParams.bufferMultiplier;
        load24FnPkdPln = &rpp_load24_f32pkd3_to_f32pln3_mirror_avx;
        load24FnPlnPln = &rpp_load24_f32pln3_to_f32pln3_mirror_avx;
        load8Fn = &rpp_load8_f32_to_f32_mirror_avx;
    }
    if(verticalFlag == 1)
    {
        vFactor += (roiPtr->xywhROI.roiHeight - 1) * srcDescPtr->strides.hStride;
        hStrideSrcIncrement = -srcDescPtr->strides.hStride;
    }
    srcPtrChannel = srcPtr + vFactor + hFactor;

    //Compute constant increment, Decrement factors used in source pointer updation
    Rpp32s srcPtrIncrement = (horizontalFlag)? -vectorIncrement : vectorIncrement;
    Rpp32u hFlipFactor = (vectorIncrement - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerChannel = (horizontalFlag)? -vectorIncrementPerChannel : vectorIncrementPerChannel;
    Rpp32u hFlipFactorPerChannel = (vectorIncrementPerChannel - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerRGB = (horizontalFlag) ? -3 : 3;
    Rpp32s srcPtrIncrementPerPixel = (horizontalFlag) ? -1 : 1;

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW and  horizontalflag = 0 and verticalflag = 0)
    if (!(horizontalFlag | verticalFlag) && (srcDescPtr->layout == dstDescPtr->layout))
    {
        Rpp32u copyLengthInBytes = bufferLength * sizeof(Rpp32f);
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp32f *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                memcpy(dstPtrRow, srcPtrRow, copyLengthInBytes);
                srcPtrRow += srcDescPtr->strides.hStride;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    // flip with fused output-layout toggle (NHWC -> NCHW)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NCHW))
    {
        Rpp32f *srcPtrRow, *dstPtrRowR, *dstPtrRowG, *dstPtrRowB;
        srcPtrRow = srcPtrChannel;
        dstPtrRowR = dstPtrChannel;
        dstPtrRowG = dstPtrRowR + dstDescPtr->strides.cStride;
        dstPtrRowB = dstPtrRowG + dstDescPtr->strides.cStride;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp32f *srcPtrTemp, *dstPtrTempR, *dstPtrTempG, *dstPtrTempB;
            srcPtrTemp = srcPtrRow;
            dstPtrTempR = dstPtrRowR;
            dstPtrTempG = dstPtrRowG;
            dstPtrTempB = dstPtrRowB;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[6];

                load24FnPkdPln(srcPtrTemp, p);     // simd loads
                rpp_store24_f32pln3_to_f32pln3_avx(dstPtrTempR, dstPtrTempG, dstPtrTempB, p);    // simd stores

                srcPtrTemp += srcPtrIncrement;
                dstPtrTempR += vectorIncrementPerChannel;
                dstPtrTempG += vectorIncrementPerChannel;
                dstPtrTempB += vectorIncrementPerChannel;
            }
            // FIXED: Only apply elementsToSkip adjustment when horizontal flip is enabled
            if (horizontalFlag)
                srcPtrTemp += hFlipFactor - 2;  // -2 to align for RGB (skip 2 elements)
            else
                srcPtrTemp += hFlipFactor;
            
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                *dstPtrTempR = srcPtrTemp[0];
                *dstPtrTempG = srcPtrTemp[1];
                *dstPtrTempB = srcPtrTemp[2];

                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTempR++;
                dstPtrTempG++;
                dstPtrTempB++;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRowR += dstDescPtr->strides.hStride;
            dstPtrRowG += dstDescPtr->strides.hStride;
            dstPtrRowB += dstDescPtr->strides.hStride;
        }
    }

    // flip with fused output-layout toggle (NCHW -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NCHW) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp32f *srcPtrRowR, *srcPtrRowG, *srcPtrRowB, *dstPtrRow;
        srcPtrRowR = srcPtrChannel;
        srcPtrRowG = srcPtrRowR + srcDescPtr->strides.cStride;
        srcPtrRowB = srcPtrRowG + srcDescPtr->strides.cStride;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp32f *srcPtrTempR, *srcPtrTempG, *srcPtrTempB, *dstPtrTemp;
            srcPtrTempR = srcPtrRowR;
            srcPtrTempG = srcPtrRowG;
            srcPtrTempB = srcPtrRowB;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
            {
                __m256 p[6];

                load24FnPlnPln(srcPtrTempR, srcPtrTempG, srcPtrTempB, p);    // simd loads
                rpp_store24_f32pln3_to_f32pkd3_avx(dstPtrTemp, p);    // simd stores

                srcPtrTempR += srcPtrIncrementPerChannel;
                srcPtrTempG += srcPtrIncrementPerChannel;
                srcPtrTempB += srcPtrIncrementPerChannel;
                dstPtrTemp += vectorIncrement;
            }

            srcPtrTempR += hFlipFactorPerChannel;
            srcPtrTempG += hFlipFactorPerChannel;
            srcPtrTempB += hFlipFactorPerChannel;

            for (; vectorLoopCount < bufferLength; vectorLoopCount++)
            {
                dstPtrTemp[0] = *srcPtrTempR;
                dstPtrTemp[1] = *srcPtrTempG;
                dstPtrTemp[2] = *srcPtrTempB;

                srcPtrTempR += srcPtrIncrementPerPixel;
                srcPtrTempG += srcPtrIncrementPerPixel;
                srcPtrTempB += srcPtrIncrementPerPixel;
                dstPtrTemp += 3;
            }

            srcPtrRowR += hStrideSrcIncrement;
            srcPtrRowG += hStrideSrcIncrement;
            srcPtrRowB += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp32f *srcPtrRow, *dstPtrRow;
        srcPtrRow = srcPtrChannel;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp32f *srcPtrTemp, *dstPtrTemp;
            srcPtrTemp = srcPtrRow;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[6];
                load24FnPkdPln(srcPtrTemp, p);    // simd loads
                rpp_store24_f32pln3_to_f32pkd3_avx(dstPtrTemp, p);    // simd stores
                srcPtrTemp += srcPtrIncrement;
                dstPtrTemp += vectorIncrement;
            }
            // FIXED: Only apply elementsToSkip adjustment when horizontal flip is enabled
            if (horizontalFlag)
                srcPtrTemp += hFlipFactor - 2;  // -2 to align for RGB (skip 2 elements)
            else
                srcPtrTemp += hFlipFactor;
            
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                dstPtrTemp[0] = srcPtrTemp[0];
                dstPtrTemp[1] = srcPtrTemp[1];
                dstPtrTemp[2] = srcPtrTemp[2];
                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTemp += 3;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW)
    else
    {
        Rpp32u alignedLength = (bufferLength / 8) * 8;
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp32f *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                Rpp32f *srcPtrTemp, *dstPtrTemp;
                srcPtrTemp = srcPtrRow;
                dstPtrTemp = dstPtrRow;

                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
                {
                    __m256 p[2];
                    load8Fn(srcPtrTemp, p);    // simd loads
                    rpp_store8_f32_to_f32_avx(dstPtrTemp, p);    // simd stores
                    srcPtrTemp += srcPtrIncrementPerChannel;
                    dstPtrTemp += vectorIncrementPerChannel;
                }
                srcPtrTemp += hFlipFactorPerChannel;
                for (; vectorLoopCount < bufferLength; vectorLoopCount++)
                {
                    *dstPtrTemp = *srcPtrTemp;
                    srcPtrTemp += srcPtrIncrementPerPixel;
                    dstPtrTemp++;
                }

                srcPtrRow += hStrideSrcIncrement;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    return RPP_SUCCESS;
}


RppStatus flip_f16_f16_host(Rpp16f *srcPtr,
                            RpptDescPtr srcDescPtr,
                            Rpp16f *dstPtr,
                            RpptDescPtr dstDescPtr,
                            Rpp32u horizontalFlag,
                            Rpp32u verticalFlag,
                            RpptROIPtr roiPtr,
                            RpptRoiType roiType,
                            RppLayoutParams layoutParams)
{
    // RpptROI roiDefault = {0, 0, (Rpp32s)srcDescPtr->w, (Rpp32s)srcDescPtr->h};
    // RpptROI roi;
    // compute_roi_validation_host(roiPtr, &roi, &roiDefault, roiType);

    Rpp32u bufferLength = roiPtr->xywhROI.roiWidth * layoutParams.bufferMultiplier;
    Rpp16f *srcPtrChannel, *dstPtrChannel;
    dstPtrChannel = dstPtr;

    Rpp32u alignedLength = (bufferLength / 24) * 24;
    Rpp32u vectorIncrement = 24;
    Rpp32u vectorIncrementPerChannel = 8;

    //Initialize hFactor, vFactor and hStrideSrcIncrement with default values (used for getting src pointer location)
    Rpp32u hFactor = roiPtr->xywhROI.xy.x * layoutParams.bufferMultiplier;
    Rpp32u vFactor = roiPtr->xywhROI.xy.y * srcDescPtr->strides.hStride;
    Rpp32s hStrideSrcIncrement = srcDescPtr->strides.hStride;

    // Initialize load functions with default values
    auto load24FnPkdPln = &rpp_load24_f16pkd3_to_f32pln3_avx;
    auto load24FnPlnPln = &rpp_load24_f16pln3_to_f32pln3_avx;
    auto load8Fn = &rpp_load8_f16_to_f32_avx;

    //Update the load functions, hFactor, vFactor and hStrideSrcIncrement based on the flags enabled
    if(horizontalFlag == 1)
    {
        hFactor += (roiPtr->xywhROI.roiWidth - vectorIncrementPerChannel) * layoutParams.bufferMultiplier;
        load24FnPkdPln = &rpp_load24_f16pkd3_to_f32pln3_mirror_avx;
        load24FnPlnPln = &rpp_load24_f16pln3_to_f32pln3_mirror_avx;
        load8Fn = &rpp_load8_f16_to_f32_mirror_avx;
    }
    if(verticalFlag == 1)
    {
        vFactor += (roiPtr->xywhROI.roiHeight - 1) * srcDescPtr->strides.hStride;
        hStrideSrcIncrement = -srcDescPtr->strides.hStride;
    }
    srcPtrChannel = srcPtr + vFactor + hFactor;

    //Compute constant increment, Decrement factors used in source pointer updation
    Rpp32s srcPtrIncrement = (horizontalFlag)? -vectorIncrement : vectorIncrement;
    Rpp32u hFlipFactor = (vectorIncrement - 3) * horizontalFlag; // subtract 3 for RGB channels
    Rpp32s srcPtrIncrementPerChannel = (horizontalFlag)? -vectorIncrementPerChannel : vectorIncrementPerChannel;
    Rpp32u hFlipFactorPerChannel = (vectorIncrementPerChannel - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerRGB = (horizontalFlag) ? -3 : 3;
    Rpp32s srcPtrIncrementPerPixel = (horizontalFlag) ? -1 : 1;

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW and  horizontalflag = 0 and verticalflag = 0)
    if (!(horizontalFlag | verticalFlag) && (srcDescPtr->layout == dstDescPtr->layout))
    {
        Rpp32u copyLengthInBytes = bufferLength * sizeof(Rpp16f);
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp16f *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                memcpy(dstPtrRow, srcPtrRow, copyLengthInBytes);
                srcPtrRow += srcDescPtr->strides.hStride;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    // flip with fused output-layout toggle (NHWC -> NCHW)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NCHW))
    {
        Rpp16f *srcPtrRow, *dstPtrRowR, *dstPtrRowG, *dstPtrRowB;
        srcPtrRow = srcPtrChannel;
        dstPtrRowR = dstPtrChannel;
        dstPtrRowG = dstPtrRowR + dstDescPtr->strides.cStride;
        dstPtrRowB = dstPtrRowG + dstDescPtr->strides.cStride;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp16f *srcPtrTemp, *dstPtrTempR, *dstPtrTempG, *dstPtrTempB;
            srcPtrTemp = srcPtrRow;
            dstPtrTempR = dstPtrRowR;
            dstPtrTempG = dstPtrRowG;
            dstPtrTempB = dstPtrRowB;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[3];

                load24FnPkdPln(srcPtrTemp, p);     // simd loads
                rpp_store24_f32pln3_to_f16pln3_avx(dstPtrTempR, dstPtrTempG, dstPtrTempB, p);    // simd stores

                srcPtrTemp += srcPtrIncrement;
                dstPtrTempR += vectorIncrementPerChannel;
                dstPtrTempG += vectorIncrementPerChannel;
                dstPtrTempB += vectorIncrementPerChannel;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                *dstPtrTempR = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)srcPtrTemp[0]);
                *dstPtrTempG = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)srcPtrTemp[1]);
                *dstPtrTempB = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)srcPtrTemp[2]);

                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTempR++;
                dstPtrTempG++;
                dstPtrTempB++;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRowR += dstDescPtr->strides.hStride;
            dstPtrRowG += dstDescPtr->strides.hStride;
            dstPtrRowB += dstDescPtr->strides.hStride;
        }
    }

    // flip with fused output-layout toggle (NCHW -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NCHW) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp16f *srcPtrRowR, *srcPtrRowG, *srcPtrRowB, *dstPtrRow;
        srcPtrRowR = srcPtrChannel;
        srcPtrRowG = srcPtrRowR + srcDescPtr->strides.cStride;
        srcPtrRowB = srcPtrRowG + srcDescPtr->strides.cStride;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp16f *srcPtrTempR, *srcPtrTempG, *srcPtrTempB, *dstPtrTemp;
            srcPtrTempR = srcPtrRowR;
            srcPtrTempG = srcPtrRowG;
            srcPtrTempB = srcPtrRowB;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
            {
                __m256 p[3];

                load24FnPlnPln(srcPtrTempR, srcPtrTempG, srcPtrTempB, p);    // simd loads
                rpp_store24_f32pln3_to_f16pkd3_avx(dstPtrTemp, p);    // simd stores

                srcPtrTempR += srcPtrIncrementPerChannel;
                srcPtrTempG += srcPtrIncrementPerChannel;
                srcPtrTempB += srcPtrIncrementPerChannel;
                dstPtrTemp += vectorIncrement;
            }

            srcPtrTempR += hFlipFactorPerChannel;
            srcPtrTempG += hFlipFactorPerChannel;
            srcPtrTempB += hFlipFactorPerChannel;

            for (; vectorLoopCount < bufferLength; vectorLoopCount++)
            {
                dstPtrTemp[0] = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)*srcPtrTempR);
                dstPtrTemp[1] = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)*srcPtrTempG);
                dstPtrTemp[2] = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)*srcPtrTempB);

                srcPtrTempR += srcPtrIncrementPerPixel;
                srcPtrTempG += srcPtrIncrementPerPixel;
                srcPtrTempB += srcPtrIncrementPerPixel;
                dstPtrTemp += 3;
            }

            srcPtrRowR += hStrideSrcIncrement;
            srcPtrRowG += hStrideSrcIncrement;
            srcPtrRowB += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp16f *srcPtrRow, *dstPtrRow;
        srcPtrRow = srcPtrChannel;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp16f *srcPtrTemp, *dstPtrTemp;
            srcPtrTemp = srcPtrRow;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[3];

                load24FnPkdPln(srcPtrTemp, p);    // simd loads
                rpp_store24_f32pln3_to_f16pkd3_avx(dstPtrTemp, p);    // simd stores

                srcPtrTemp += srcPtrIncrement;
                dstPtrTemp += vectorIncrement;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                dstPtrTemp[0] = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)srcPtrTemp[0]);
                dstPtrTemp[1] = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)srcPtrTemp[1]);
                dstPtrTemp[2] = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)srcPtrTemp[2]);
                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTemp += 3;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW)
    else
    {
        Rpp32u alignedLength = (bufferLength / 8) * 8;
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp16f *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                Rpp16f *srcPtrTemp, *dstPtrTemp;
                srcPtrTemp = srcPtrRow;
                dstPtrTemp = dstPtrRow;

                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
                {
                    __m256 p[1];

                    load8Fn(srcPtrTemp, p);    // simd loads
                    rpp_store8_f32_to_f16_avx(dstPtrTemp, p);    // simd stores

                    srcPtrTemp += srcPtrIncrementPerChannel;
                    dstPtrTemp += vectorIncrementPerChannel;
                }
                srcPtrTemp += hFlipFactorPerChannel;
                for (; vectorLoopCount < bufferLength; vectorLoopCount++)
                {
                    *dstPtrTemp = (Rpp16f) RPPPIXELCHECKF32((Rpp32f)*srcPtrTemp);
                    srcPtrTemp += srcPtrIncrementPerPixel;
                    dstPtrTemp++;
                }

                srcPtrRow += hStrideSrcIncrement;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    return RPP_SUCCESS;
}

RppStatus flip_i8_i8_host(Rpp8s *srcPtr,
                          RpptDescPtr srcDescPtr,
                          Rpp8s *dstPtr,
                          RpptDescPtr dstDescPtr,
                          Rpp32u horizontalFlag,
                          Rpp32u verticalFlag,
                          RpptROIPtr roiPtr,
                          RpptRoiType roiType,
                          RppLayoutParams layoutParams)
{
    // RpptROI roiDefault = {0, 0, (Rpp32s)srcDescPtr->w, (Rpp32s)srcDescPtr->h};
    // RpptROI roi;
    // compute_roi_validation_host(roiPtr, &roi, &roiDefault, roiType);

    Rpp32u bufferLength = roiPtr->xywhROI.roiWidth * layoutParams.bufferMultiplier;
    Rpp8s *srcPtrChannel, *dstPtrChannel;
    dstPtrChannel = dstPtr;

    Rpp32u alignedLength = (bufferLength / 48) * 48;
    Rpp32u vectorIncrement = 48;
    Rpp32u vectorIncrementPerChannel = 16;

    //Initialize hFactor, vFactor and hStrideSrcIncrement with default values (used for getting src pointer location)
    Rpp32u hFactor = roiPtr->xywhROI.xy.x * layoutParams.bufferMultiplier;
    Rpp32u vFactor = roiPtr->xywhROI.xy.y * srcDescPtr->strides.hStride;
    Rpp32s hStrideSrcIncrement = srcDescPtr->strides.hStride;

    //Initialize load functions with default values
    auto load48FnPkdPln = &rpp_load48_i8pkd3_to_f32pln3_avx;
    auto load48FnPlnPln = &rpp_load48_i8pln3_to_f32pln3_avx;
    auto load16Fn = &rpp_load16_i8_to_f32_avx;

    //Update the load functions, hFactor, vFactor and hStrideSrcIncrement based on the flags enabled
    if(horizontalFlag == 1)
    {
        hFactor += (roiPtr->xywhROI.roiWidth - vectorIncrementPerChannel) * layoutParams.bufferMultiplier;
        load48FnPkdPln = &rpp_load48_i8pkd3_to_f32pln3_mirror_avx;
        load48FnPlnPln = &rpp_load48_i8pln3_to_f32pln3_mirror_avx;
        load16Fn = &rpp_load16_i8_to_f32_mirror_avx;
    }
    if(verticalFlag == 1)
    {
        vFactor += (roiPtr->xywhROI.roiHeight - 1) * srcDescPtr->strides.hStride;
        hStrideSrcIncrement = -srcDescPtr->strides.hStride;
    }
    srcPtrChannel = srcPtr + vFactor + hFactor;

    //Compute constant increment, Decrement factors used in source pointer updation
    Rpp32s srcPtrIncrement = (horizontalFlag)? -vectorIncrement : vectorIncrement;
    Rpp32u hFlipFactor = (vectorIncrement - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerChannel = (horizontalFlag)? -vectorIncrementPerChannel : vectorIncrementPerChannel;
    Rpp32u hFlipFactorPerChannel = (vectorIncrementPerChannel - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerRGB = (horizontalFlag) ? -3 : 3;
    Rpp32s srcPtrIncrementPerPixel = (horizontalFlag) ? -1 : 1;

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW and  horizontalflag = 0 and verticalflag = 0)
    if (!(horizontalFlag | verticalFlag) && (srcDescPtr->layout == dstDescPtr->layout))
    {
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp8s *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                memcpy(dstPtrRow, srcPtrRow, bufferLength);
                srcPtrRow += srcDescPtr->strides.hStride;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    // flip with fused output-layout toggle (NHWC -> NCHW)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NCHW))
    {
        Rpp8s *srcPtrRow, *dstPtrRowR, *dstPtrRowG, *dstPtrRowB;
        srcPtrRow = srcPtrChannel;
        dstPtrRowR = dstPtrChannel;
        dstPtrRowG = dstPtrRowR + dstDescPtr->strides.cStride;
        dstPtrRowB = dstPtrRowG + dstDescPtr->strides.cStride;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp8s *srcPtrTemp, *dstPtrTempR, *dstPtrTempG, *dstPtrTempB;
            srcPtrTemp = srcPtrRow;
            dstPtrTempR = dstPtrRowR;
            dstPtrTempG = dstPtrRowG;
            dstPtrTempB = dstPtrRowB;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[6];

                load48FnPkdPln (srcPtrTemp, p);     // simd loads
                rpp_store48_f32pln3_to_i8pln3_avx(dstPtrTempR, dstPtrTempG, dstPtrTempB, p);    // simd stores

                srcPtrTemp += srcPtrIncrement;
                dstPtrTempR += vectorIncrementPerChannel;
                dstPtrTempG += vectorIncrementPerChannel;
                dstPtrTempB += vectorIncrementPerChannel;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                *dstPtrTempR = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (srcPtrTemp[0]));
                *dstPtrTempG = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (srcPtrTemp[1]));
                *dstPtrTempB = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (srcPtrTemp[2]));

                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTempR++;
                dstPtrTempG++;
                dstPtrTempB++;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRowR += dstDescPtr->strides.hStride;
            dstPtrRowG += dstDescPtr->strides.hStride;
            dstPtrRowB += dstDescPtr->strides.hStride;
        }
    }

    // flip with fused output-layout toggle (NCHW -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NCHW) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp8s *srcPtrRowR, *srcPtrRowG, *srcPtrRowB, *dstPtrRow;
        srcPtrRowR = srcPtrChannel;
        srcPtrRowG = srcPtrRowR + srcDescPtr->strides.cStride;
        srcPtrRowB = srcPtrRowG + srcDescPtr->strides.cStride;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp8s *srcPtrTempR, *srcPtrTempG, *srcPtrTempB, *dstPtrTemp;
            srcPtrTempR = srcPtrRowR;
            srcPtrTempG = srcPtrRowG;
            srcPtrTempB = srcPtrRowB;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
            {
                __m256 p[6];

                load48FnPlnPln(srcPtrTempR, srcPtrTempG, srcPtrTempB, p);    // simd loads
                rpp_store48_f32pln3_to_i8pkd3_avx(dstPtrTemp, p);    // simd stores

                srcPtrTempR += srcPtrIncrementPerChannel;
                srcPtrTempG += srcPtrIncrementPerChannel;
                srcPtrTempB += srcPtrIncrementPerChannel;
                dstPtrTemp += vectorIncrement;
            }

            srcPtrTempR += hFlipFactorPerChannel;
            srcPtrTempG += hFlipFactorPerChannel;
            srcPtrTempB += hFlipFactorPerChannel;

            for (; vectorLoopCount < bufferLength; vectorLoopCount++)
            {
                dstPtrTemp[0] = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (*srcPtrTempR));
                dstPtrTemp[1] = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (*srcPtrTempG));
                dstPtrTemp[2] = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (*srcPtrTempB));

                srcPtrTempR += srcPtrIncrementPerPixel;
                srcPtrTempG += srcPtrIncrementPerPixel;
                srcPtrTempB += srcPtrIncrementPerPixel;
                dstPtrTemp += 3;
            }

            srcPtrRowR += hStrideSrcIncrement;;
            srcPtrRowG += hStrideSrcIncrement;
            srcPtrRowB += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC)
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC) && (dstDescPtr->layout == RpptLayout::NHWC))
    {
        Rpp8s *srcPtrRow, *dstPtrRow;
        srcPtrRow = srcPtrChannel;
        dstPtrRow = dstPtrChannel;

        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
        {
            Rpp8s *srcPtrTemp, *dstPtrTemp;
            srcPtrTemp = srcPtrRow;
            dstPtrTemp = dstPtrRow;

            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement)
            {
                __m256 p[6];
                load48FnPkdPln(srcPtrTemp, p);    // simd loads
                rpp_store48_f32pln3_to_i8pkd3_avx(dstPtrTemp, p);    // simd stores
                srcPtrTemp += srcPtrIncrement;
                dstPtrTemp += vectorIncrement;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3)
            {
                dstPtrTemp[0] = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (srcPtrTemp[0]));
                dstPtrTemp[1] = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (srcPtrTemp[1]));
                dstPtrTemp[2] = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (srcPtrTemp[2]));
                srcPtrTemp += srcPtrIncrementPerRGB;
                dstPtrTemp += 3;
            }

            srcPtrRow += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }

    // flip without fused output-layout toggle (NHWC -> NHWC or NCHW -> NCHW)
    else
    {
        Rpp32u alignedLength = (bufferLength / 16) * 16;
        for(int c = 0; c < layoutParams.channelParam; c++)
        {
            Rpp8s *srcPtrRow, *dstPtrRow;
            srcPtrRow = srcPtrChannel;
            dstPtrRow = dstPtrChannel;

            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++)
            {
                Rpp8s *srcPtrTemp, *dstPtrTemp;
                srcPtrTemp = srcPtrRow;
                dstPtrTemp = dstPtrRow;

                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel)
                {
                    __m256 p[2];
                    load16Fn(srcPtrTemp, p);    // simd loads
                    rpp_store16_f32_to_i8_avx(dstPtrTemp, p);    // simd stores
                    srcPtrTemp += srcPtrIncrementPerChannel;
                    dstPtrTemp += vectorIncrementPerChannel;
                }
                for (; vectorLoopCount < bufferLength; vectorLoopCount++)
                {
                    *dstPtrTemp = (Rpp8s) RPPPIXELCHECKI8((Rpp32f) (*srcPtrTemp));
                    srcPtrTemp += srcPtrIncrementPerPixel;
                    dstPtrTemp++;
                }

                srcPtrRow += hStrideSrcIncrement;
                dstPtrRow += dstDescPtr->strides.hStride;
            }

            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }

    return RPP_SUCCESS;
}

int main(int argc, char* argv[])
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <input_image | input_folder>\n";
        return 1;
    }

    std::cout << "==========================================\n";
    std::cout << "  RPP Flip Operation Test (AVX Enabled)  \n";
    std::cout << "  Supports: JPG, PNG, BMP, TGA           \n";
    std::cout << "==========================================\n\n";

    fs::path inputPath(argv[1]);

    // --------------------------------------------------
    // Folder input → ONLY F32
    // --------------------------------------------------
    if (fs::is_directory(inputPath))
    {
        std::cout << "--- F32 Folder Tests ---\n";
        processFolderF32(inputPath);
    }
    // --------------------------------------------------
    // Single image input → U8 + F32
    // --------------------------------------------------
    else
    {
        Image input;
        if (!loadImage(argv[1], input))
            return 1;

        std::cout << "\n--- U8 Tests ---\n";
        testFlipU8(input, true,  false, "output_u8_horizontal.jpg");
        testFlipU8(input, false, true,  "output_u8_vertical.jpg");
        testFlipU8(input, true,  true,  "output_u8_both.jpg");
        testFlipU8(input, false, false, "output_u8_none.jpg");

        std::cout << "\n--- F32 Tests ---\n";
        testFlipF32(input, true,  false, "output_f32_horizontal.jpg");
        testFlipF32(input, false, true,  "output_f32_vertical.jpg");
        testFlipF32(input, true,  true,  "output_f32_both.jpg");
    }

    std::cout << "\n==========================================\n";
    std::cout << "  All tests complete!                     \n";
    std::cout << "==========================================\n";

    return 0;
}
