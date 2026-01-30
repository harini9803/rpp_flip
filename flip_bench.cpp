// benchmark_rpp_opencv_complete.cpp
// Complete benchmark with production RPP code embedded
// No external dependencies except OpenCV

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>
#include <dirent.h>
#include <algorithm>
#include <cstring>
#include <immintrin.h>

using namespace std;
using namespace cv;
using namespace chrono;

#define IMAGE_PATH "1080p_128images_dataset/"

// ===============================
// RPP Type Definitions
// ===============================
typedef uint8_t  Rpp8u;
typedef uint32_t Rpp32u;
typedef int32_t  Rpp32s;
typedef float    Rpp32f;

typedef enum { NHWC = 0, NCHW = 1 } RpptLayout;
typedef enum { XYWH = 0 } RpptRoiType;
typedef enum { RPP_SUCCESS = 0 } RppStatus;

typedef struct { Rpp32s x, y; } RpptXY;
typedef struct { RpptXY xy; Rpp32s roiWidth, roiHeight; } RpptXYWH;
typedef union { RpptXYWH xywhROI; } RpptROI;
typedef RpptROI* RpptROIPtr;

typedef struct {
    Rpp32u n, h, w, c;
    RpptLayout layout;
    struct { Rpp32u nStride, hStride, wStride, cStride; } strides;
} RpptDesc;
typedef RpptDesc* RpptDescPtr;

typedef struct { Rpp32u bufferMultiplier, channelParam; } RppLayoutParams;

// ===============================
// SIMD Constants
// ===============================
const __m128i xmm_px0 = _mm_setzero_si128();
const __m256  avx_p0  = _mm256_setzero_ps();
const __m128i xmm_pxMask00To03 = _mm_setr_epi8(0,1,2,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask04To07 = _mm_setr_epi8(4,5,6,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask08To11 = _mm_setr_epi8(8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask12To15 = _mm_setr_epi8(12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskR = _mm_setr_epi8(0,3,6,9,12,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskG = _mm_setr_epi8(1,4,7,10,13,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskB = _mm_setr_epi8(2,5,8,11,14,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskRMirror = _mm_setr_epi8(15,12,9,6,3,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskGMirror = _mm_setr_epi8(13,10,7,4,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMaskBMirror = _mm_setr_epi8(14,11,8,5,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask15To12 = _mm_setr_epi8(15,14,13,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask11To08 = _mm_setr_epi8(11,10,9,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask07To04 = _mm_setr_epi8(7,6,5,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
const __m128i xmm_pxMask03To00 = _mm_setr_epi8(3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

#define RPPPIXELCHECK(value) ((value) < 0 ? 0 : ((value) > 255 ? 255 : (value)))

// ===============================
// U8 SIMD Helper Functions
// ===============================
inline void rpp_load48_u8pkd3_to_f32pln3_avx(Rpp8u *srcPtr, __m256 *p) {
    __m128i px[4];
    px[0] = _mm_loadu_si128((__m128i *)srcPtr);
    px[1] = _mm_loadu_si128((__m128i *)(srcPtr + 12));
    px[2] = _mm_loadu_si128((__m128i *)(srcPtr + 24));
    px[3] = _mm_loadu_si128((__m128i *)(srcPtr + 36));
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskR), _mm_shuffle_epi8(px[1], xmm_pxMaskR)));
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskR), _mm_shuffle_epi8(px[3], xmm_pxMaskR)));
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskG), _mm_shuffle_epi8(px[1], xmm_pxMaskG)));
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskG), _mm_shuffle_epi8(px[3], xmm_pxMaskG)));
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMaskB), _mm_shuffle_epi8(px[1], xmm_pxMaskB)));
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMaskB), _mm_shuffle_epi8(px[3], xmm_pxMaskB)));
}

inline void rpp_load48_u8pkd3_to_f32pln3_mirror_avx(Rpp8u *srcPtr, __m256 *p) {
    __m128i px[4];
    px[0] = _mm_loadu_si128((__m128i *)srcPtr);
    px[1] = _mm_loadu_si128((__m128i *)(srcPtr + 12));
    px[2] = _mm_loadu_si128((__m128i *)(srcPtr + 24));
    px[3] = _mm_loadu_si128((__m128i *)(srcPtr + 36));
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskRMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskRMirror)));
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskRMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskRMirror)));
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskGMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskGMirror)));
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskGMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskGMirror)));
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[3], xmm_pxMaskBMirror), _mm_shuffle_epi8(px[2], xmm_pxMaskBMirror)));
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMaskBMirror), _mm_shuffle_epi8(px[0], xmm_pxMaskBMirror)));
}

inline void rpp_load48_u8pln3_to_f32pln3_avx(Rpp8u *srcPtrR, Rpp8u *srcPtrG, Rpp8u *srcPtrB, __m256 *p) {
    __m128i px[3];
    px[0] = _mm_loadu_si128((__m128i *)srcPtrR);
    px[1] = _mm_loadu_si128((__m128i *)srcPtrG);
    px[2] = _mm_loadu_si128((__m128i *)srcPtrB);
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask00To03), _mm_shuffle_epi8(px[0], xmm_pxMask04To07)));
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask08To11), _mm_shuffle_epi8(px[0], xmm_pxMask12To15)));
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask00To03), _mm_shuffle_epi8(px[1], xmm_pxMask04To07)));
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask08To11), _mm_shuffle_epi8(px[1], xmm_pxMask12To15)));
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask00To03), _mm_shuffle_epi8(px[2], xmm_pxMask04To07)));
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask08To11), _mm_shuffle_epi8(px[2], xmm_pxMask12To15)));
}

inline void rpp_load48_u8pln3_to_f32pln3_mirror_avx(Rpp8u *srcPtrR, Rpp8u *srcPtrG, Rpp8u *srcPtrB, __m256 *p) {
    __m128i px[3];
    px[0] = _mm_loadu_si128((__m128i *)srcPtrR);
    px[1] = _mm_loadu_si128((__m128i *)srcPtrG);
    px[2] = _mm_loadu_si128((__m128i *)srcPtrB);
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask15To12), _mm_shuffle_epi8(px[0], xmm_pxMask11To08)));
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[0], xmm_pxMask07To04), _mm_shuffle_epi8(px[0], xmm_pxMask03To00)));
    p[2] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask15To12), _mm_shuffle_epi8(px[1], xmm_pxMask11To08)));
    p[3] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[1], xmm_pxMask07To04), _mm_shuffle_epi8(px[1], xmm_pxMask03To00)));
    p[4] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask15To12), _mm_shuffle_epi8(px[2], xmm_pxMask11To08)));
    p[5] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px[2], xmm_pxMask07To04), _mm_shuffle_epi8(px[2], xmm_pxMask03To00)));
}

inline void rpp_load16_u8_to_f32_avx(Rpp8u *srcPtr, __m256 *p) {
    __m128i px = _mm_loadu_si128((__m128i *)srcPtr);
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask00To03), _mm_shuffle_epi8(px, xmm_pxMask04To07)));
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask08To11), _mm_shuffle_epi8(px, xmm_pxMask12To15)));
}

inline void rpp_load16_u8_to_f32_mirror_avx(Rpp8u *srcPtr, __m256 *p) {
    __m128i px = _mm_loadu_si128((__m128i *)srcPtr);
    p[0] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask15To12), _mm_shuffle_epi8(px, xmm_pxMask11To08)));
    p[1] = _mm256_cvtepi32_ps(_mm256_setr_m128i(_mm_shuffle_epi8(px, xmm_pxMask07To04), _mm_shuffle_epi8(px, xmm_pxMask03To00)));
}

inline void rpp_store48_f32pln3_to_u8pln3_avx(Rpp8u *dstPtrR, Rpp8u *dstPtrG, Rpp8u *dstPtrB, __m256 *p) {
    __m256i pxCvt;
    __m128i px[4];
    pxCvt = _mm256_cvtps_epi32(p[0]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    pxCvt = _mm256_cvtps_epi32(p[1]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    px[0] = _mm_packus_epi16(px[2], px[3]);
    pxCvt = _mm256_cvtps_epi32(p[2]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    pxCvt = _mm256_cvtps_epi32(p[3]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    px[1] = _mm_packus_epi16(px[2], px[3]);
    pxCvt = _mm256_cvtps_epi32(p[4]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    pxCvt = _mm256_cvtps_epi32(p[5]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    px[2] = _mm_packus_epi16(px[2], px[3]);
    _mm_storeu_si128((__m128i *)dstPtrR, px[0]);
    _mm_storeu_si128((__m128i *)dstPtrG, px[1]);
    _mm_storeu_si128((__m128i *)dstPtrB, px[2]);
}

inline void rpp_store48_f32pln3_to_u8pkd3_avx(Rpp8u *dstPtr, __m256 *p) {
    __m256i pxCvt[3];
    __m128i px[5];
    __m128i pxMask = _mm_setr_epi8(0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12, 13, 14, 15);

    pxCvt[0] = _mm256_cvtps_epi32(p[0]);
    pxCvt[1] = _mm256_cvtps_epi32(p[2]);
    pxCvt[2] = _mm256_cvtps_epi32(p[4]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 0), _mm256_extracti128_si256(pxCvt[1], 0));
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 0), xmm_px0);
    px[0] = _mm_packus_epi16(px[3], px[4]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 1), _mm256_extracti128_si256(pxCvt[1], 1));
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 1), xmm_px0);
    px[1] = _mm_packus_epi16(px[3], px[4]);
    pxCvt[0] = _mm256_cvtps_epi32(p[1]);
    pxCvt[1] = _mm256_cvtps_epi32(p[3]);
    pxCvt[2] = _mm256_cvtps_epi32(p[5]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 0), _mm256_extracti128_si256(pxCvt[1], 0));
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 0), xmm_px0);
    px[2] = _mm_packus_epi16(px[3], px[4]);
    px[3] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[0], 1), _mm256_extracti128_si256(pxCvt[1], 1));
    px[4] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt[2], 1), xmm_px0);
    px[3] = _mm_packus_epi16(px[3], px[4]);
    px[0] = _mm_shuffle_epi8(px[0], pxMask);
    px[1] = _mm_shuffle_epi8(px[1], pxMask);
    px[2] = _mm_shuffle_epi8(px[2], pxMask);
    px[3] = _mm_shuffle_epi8(px[3], pxMask);
    _mm_storeu_si128((__m128i *)dstPtr, px[0]);
    _mm_storeu_si128((__m128i *)(dstPtr + 12), px[1]);
    _mm_storeu_si128((__m128i *)(dstPtr + 24), px[2]);
    _mm_storeu_si128((__m128i *)(dstPtr + 36), px[3]);
}

inline void rpp_store16_f32_to_u8_avx(Rpp8u *dstPtr, __m256 *p) {
    __m256i pxCvt;
    __m128i px[3];
    pxCvt = _mm256_cvtps_epi32(p[0]);
    px[1] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    pxCvt = _mm256_cvtps_epi32(p[1]);
    px[2] = _mm_packus_epi32(_mm256_extracti128_si256(pxCvt, 0), _mm256_extracti128_si256(pxCvt, 1));
    px[0] = _mm_packus_epi16(px[1], px[2]);
    _mm_storeu_si128((__m128i *)dstPtr, px[0]);
}

// ===============================
// F32 SIMD Helper Functions
// ===============================
inline void rpp_load8_f32_to_f32_avx(Rpp32f *srcPtr, __m256 *p) {
    p[0] = _mm256_loadu_ps(srcPtr);
}

inline void rpp_load8_f32_to_f32_mirror_avx(Rpp32f *srcPtr, __m256 *p) {
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    p[0] = _mm256_loadu_ps(srcPtr);
    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask);
}

inline void rpp_store8_f32_to_f32_avx(Rpp32f *dstPtr, __m256 *p) {
    _mm256_storeu_ps(dstPtr, p[0]);
}

inline void rpp_load24_f32pkd3_to_f32pln3_avx(Rpp32f *srcPtr, __m256 *p) {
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

inline void rpp_load24_f32pkd3_to_f32pln3_mirror_avx(Rpp32f *srcPtr, __m256 *p) {
    __m128 p128[8];
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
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
    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask);
    p[1] = _mm256_permutevar8x32_ps(p[1], pxMask);
    p[2] = _mm256_permutevar8x32_ps(p[2], pxMask);
}

inline void rpp_load24_f32pln3_to_f32pln3_avx(Rpp32f *srcPtrR, Rpp32f *srcPtrG, Rpp32f *srcPtrB, __m256 *p) {
    p[0] = _mm256_loadu_ps(srcPtrR);
    p[1] = _mm256_loadu_ps(srcPtrG);
    p[2] = _mm256_loadu_ps(srcPtrB);
}

inline void rpp_load24_f32pln3_to_f32pln3_mirror_avx(Rpp32f *srcPtrR, Rpp32f *srcPtrG, Rpp32f *srcPtrB, __m256 *p) {
    __m256i pxMask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    p[0] = _mm256_loadu_ps(srcPtrR);
    p[1] = _mm256_loadu_ps(srcPtrG);
    p[2] = _mm256_loadu_ps(srcPtrB);
    p[0] = _mm256_permutevar8x32_ps(p[0], pxMask);
    p[1] = _mm256_permutevar8x32_ps(p[1], pxMask);
    p[2] = _mm256_permutevar8x32_ps(p[2], pxMask);
}

inline void rpp_store24_f32pln3_to_f32pln3_avx(Rpp32f *dstPtrR, Rpp32f *dstPtrG, Rpp32f *dstPtrB, __m256 *p) {
    _mm256_storeu_ps(dstPtrR, p[0]);
    _mm256_storeu_ps(dstPtrG, p[1]);
    _mm256_storeu_ps(dstPtrB, p[2]);
}

inline void rpp_store24_f32pln3_to_f32pkd3_avx(Rpp32f *dstPtr, __m256 *p) {
    __m256 pTemp[4], pRow[4];
    pTemp[0] = _mm256_shuffle_ps(p[0], p[1], 0x44);
    pTemp[2] = _mm256_shuffle_ps(p[0], p[1], 0xEE);
    pTemp[1] = _mm256_shuffle_ps(p[2], avx_p0, 0x44);
    pTemp[3] = _mm256_shuffle_ps(p[2], avx_p0, 0xEE);
    pRow[0] = _mm256_shuffle_ps(pTemp[0], pTemp[1], 0x88);
    pRow[1] = _mm256_shuffle_ps(pTemp[0], pTemp[1], 0xDD);
    pRow[2] = _mm256_shuffle_ps(pTemp[2], pTemp[3], 0x88);
    pRow[3] = _mm256_shuffle_ps(pTemp[2], pTemp[3], 0xDD);

    __m128 p128[4];
    p128[0] = _mm256_castps256_ps128(pRow[0]);
    p128[1] = _mm256_castps256_ps128(pRow[1]);
    p128[2] = _mm256_castps256_ps128(pRow[2]);
    p128[3] = _mm256_castps256_ps128(pRow[3]);
    _mm_storeu_ps(dstPtr, p128[0]);
    _mm_storeu_ps(dstPtr + 3, p128[1]);
    _mm_storeu_ps(dstPtr + 6, p128[2]);
    _mm_storeu_ps(dstPtr + 9, p128[3]);

    p128[0] = _mm256_extractf128_ps(pRow[0], 1);
    p128[1] = _mm256_extractf128_ps(pRow[1], 1);
    p128[2] = _mm256_extractf128_ps(pRow[2], 1);
    p128[3] = _mm256_extractf128_ps(pRow[3], 1);
    _mm_storeu_ps(dstPtr + 12, p128[0]);
    _mm_storeu_ps(dstPtr + 15, p128[1]);
    _mm_storeu_ps(dstPtr + 18, p128[2]);
    _mm_storeu_ps(dstPtr + 21, p128[3]);
}

// ===============================
// Production RPP Flip Functions
// ===============================
RppStatus flip_u8_u8_host(Rpp8u *srcPtr, RpptDescPtr srcDescPtr, Rpp8u *dstPtr, RpptDescPtr dstDescPtr,
                          Rpp32u horizontalFlag, Rpp32u verticalFlag, RpptROIPtr roiPtr,
                          RpptRoiType roiType, RppLayoutParams layoutParams)
{
    Rpp32u bufferLength = roiPtr->xywhROI.roiWidth * layoutParams.bufferMultiplier;
    Rpp8u *srcPtrChannel = srcPtr, *dstPtrChannel = dstPtr;
    Rpp32u alignedLength = (bufferLength / 48) * 48;
    Rpp32u vectorIncrement = 48, vectorIncrementPerChannel = 16;
    Rpp32u hFactor = roiPtr->xywhROI.xy.x * layoutParams.bufferMultiplier;
    Rpp32u vFactor = roiPtr->xywhROI.xy.y * srcDescPtr->strides.hStride;
    Rpp32s hStrideSrcIncrement = srcDescPtr->strides.hStride;

    auto load48FnPkdPln = &rpp_load48_u8pkd3_to_f32pln3_avx;
    auto load48FnPlnPln = &rpp_load48_u8pln3_to_f32pln3_avx;
    auto load16Fn = &rpp_load16_u8_to_f32_avx;

    if(horizontalFlag == 1) {
        hFactor += (roiPtr->xywhROI.roiWidth - vectorIncrementPerChannel) * layoutParams.bufferMultiplier;
        load48FnPkdPln = &rpp_load48_u8pkd3_to_f32pln3_mirror_avx;
        load48FnPlnPln = &rpp_load48_u8pln3_to_f32pln3_mirror_avx;
        load16Fn = &rpp_load16_u8_to_f32_mirror_avx;
    }
    if(verticalFlag == 1) {
        vFactor += (roiPtr->xywhROI.roiHeight - 1) * srcDescPtr->strides.hStride;
        hStrideSrcIncrement = -srcDescPtr->strides.hStride;
    }
    srcPtrChannel = srcPtr + vFactor + hFactor;

    Rpp32s srcPtrIncrement = (horizontalFlag)? -vectorIncrement : vectorIncrement;
    Rpp32u hFlipFactor = (vectorIncrement - 3) * horizontalFlag;
    Rpp32s srcPtrIncrementPerChannel = (horizontalFlag)? -vectorIncrementPerChannel : vectorIncrementPerChannel;
    Rpp32u hFlipFactorPerChannel = (vectorIncrementPerChannel - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerRGB = (horizontalFlag) ? -3 : 3;
    Rpp32s srcPtrIncrementPerPixel = (horizontalFlag) ? -1 : 1;

    if (!(horizontalFlag | verticalFlag) && (srcDescPtr->layout == dstDescPtr->layout)) {
        for(int c = 0; c < layoutParams.channelParam; c++) {
            Rpp8u *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                memcpy(dstPtrRow, srcPtrRow, bufferLength);
                srcPtrRow += srcDescPtr->strides.hStride;
                dstPtrRow += dstDescPtr->strides.hStride;
            }
            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == NHWC) && (dstDescPtr->layout == NCHW)) {
        Rpp8u *srcPtrRow = srcPtrChannel;
        Rpp8u *dstPtrRowR = dstPtrChannel, *dstPtrRowG = dstPtrRowR + dstDescPtr->strides.cStride;
        Rpp8u *dstPtrRowB = dstPtrRowG + dstDescPtr->strides.cStride;
        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
            Rpp8u *srcPtrTemp = srcPtrRow, *dstPtrTempR = dstPtrRowR, *dstPtrTempG = dstPtrRowG, *dstPtrTempB = dstPtrRowB;
            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement) {
                __m256 p[6];
                load48FnPkdPln(srcPtrTemp, p);
                rpp_store48_f32pln3_to_u8pln3_avx(dstPtrTempR, dstPtrTempG, dstPtrTempB, p);
                srcPtrTemp += srcPtrIncrement;
                dstPtrTempR += vectorIncrementPerChannel;
                dstPtrTempG += vectorIncrementPerChannel;
                dstPtrTempB += vectorIncrementPerChannel;
            }
            srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3) {
                *dstPtrTempR++ = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[0]));
                *dstPtrTempG++ = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[1]));
                *dstPtrTempB++ = (Rpp8u) RPPPIXELCHECK((Rpp32f) (srcPtrTemp[2]));
                srcPtrTemp += srcPtrIncrementPerRGB;
            }
            srcPtrRow += hStrideSrcIncrement;
            dstPtrRowR += dstDescPtr->strides.hStride;
            dstPtrRowG += dstDescPtr->strides.hStride;
            dstPtrRowB += dstDescPtr->strides.hStride;
        }
    }
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == NCHW) && (dstDescPtr->layout == NHWC)) {
        Rpp8u *srcPtrRowR = srcPtrChannel, *srcPtrRowG = srcPtrRowR + srcDescPtr->strides.cStride;
        Rpp8u *srcPtrRowB = srcPtrRowG + srcDescPtr->strides.cStride, *dstPtrRow = dstPtrChannel;
        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
            Rpp8u *srcPtrTempR = srcPtrRowR, *srcPtrTempG = srcPtrRowG, *srcPtrTempB = srcPtrRowB, *dstPtrTemp = dstPtrRow;
            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel) {
                __m256 p[6];
                load48FnPlnPln(srcPtrTempR, srcPtrTempG, srcPtrTempB, p);
                rpp_store48_f32pln3_to_u8pkd3_avx(dstPtrTemp, p);
                srcPtrTempR += srcPtrIncrementPerChannel;
                srcPtrTempG += srcPtrIncrementPerChannel;
                srcPtrTempB += srcPtrIncrementPerChannel;
                dstPtrTemp += vectorIncrement;
            }
            srcPtrTempR += hFlipFactorPerChannel;
            srcPtrTempG += hFlipFactorPerChannel;
            srcPtrTempB += hFlipFactorPerChannel;
            for (; vectorLoopCount < bufferLength; vectorLoopCount++) {
                dstPtrTemp[0] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTempR));
                dstPtrTemp[1] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTempG));
                dstPtrTemp[2] = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTempB));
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
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == NHWC) && (dstDescPtr->layout == NHWC)) {
        // Fast path for vertical-only flip: use memcpy per row
        if (!horizontalFlag && verticalFlag) {
            Rpp8u *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                memcpy(dstPtrRow, srcPtrRow, bufferLength);
                srcPtrRow += hStrideSrcIncrement;
                dstPtrRow += dstDescPtr->strides.hStride;
            }
        }
        // SIMD path for horizontal or both flips
        else {
            Rpp8u *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                Rpp8u *srcPtrTemp = srcPtrRow, *dstPtrTemp = dstPtrRow;
                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement) {
                    __m256 p[6];
                    load48FnPkdPln(srcPtrTemp, p);
                    rpp_store48_f32pln3_to_u8pkd3_avx(dstPtrTemp, p);
                    srcPtrTemp += srcPtrIncrement;
                    dstPtrTemp += vectorIncrement;
                }
                srcPtrTemp += hFlipFactor;
                for (; vectorLoopCount < bufferLength; vectorLoopCount += 3) {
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
    }
    else {
        Rpp32u alignedLength = (bufferLength / 16) * 16;
        for(int c = 0; c < layoutParams.channelParam; c++) {
            Rpp8u *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                Rpp8u *srcPtrTemp = srcPtrRow, *dstPtrTemp = dstPtrRow;
                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel) {
                    __m256 p[2];
                    load16Fn(srcPtrTemp, p);
                    rpp_store16_f32_to_u8_avx(dstPtrTemp, p);
                    srcPtrTemp += srcPtrIncrementPerChannel;
                    dstPtrTemp += vectorIncrementPerChannel;
                }
                srcPtrTemp += hFlipFactorPerChannel;
                for (; vectorLoopCount < bufferLength; vectorLoopCount++) {
                    *dstPtrTemp++ = (Rpp8u) RPPPIXELCHECK((Rpp32f) (*srcPtrTemp));
                    srcPtrTemp += srcPtrIncrementPerPixel;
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

RppStatus flip_f32_f32_host(Rpp32f *srcPtr, RpptDescPtr srcDescPtr, Rpp32f *dstPtr, RpptDescPtr dstDescPtr,
                            Rpp32u horizontalFlag, Rpp32u verticalFlag, RpptROIPtr roiPtr,
                            RpptRoiType roiType, RppLayoutParams layoutParams)
{
    Rpp32u bufferLength = roiPtr->xywhROI.roiWidth * layoutParams.bufferMultiplier;
    Rpp32f *srcPtrChannel = srcPtr, *dstPtrChannel = dstPtr;
    Rpp32u alignedLength = (bufferLength / 24) * 24;
    Rpp32u vectorIncrement = 24, vectorIncrementPerChannel = 8;
    Rpp32u hFactor = roiPtr->xywhROI.xy.x * layoutParams.bufferMultiplier;
    Rpp32u vFactor = roiPtr->xywhROI.xy.y * srcDescPtr->strides.hStride;
    Rpp32s hStrideSrcIncrement = srcDescPtr->strides.hStride;

    auto load24FnPkdPln = &rpp_load24_f32pkd3_to_f32pln3_avx;
    auto load24FnPlnPln = &rpp_load24_f32pln3_to_f32pln3_avx;
    auto load8Fn = &rpp_load8_f32_to_f32_avx;

    if(horizontalFlag == 1) {
        hFactor += (roiPtr->xywhROI.roiWidth - vectorIncrementPerChannel) * layoutParams.bufferMultiplier;
        load24FnPkdPln = &rpp_load24_f32pkd3_to_f32pln3_mirror_avx;
        load24FnPlnPln = &rpp_load24_f32pln3_to_f32pln3_mirror_avx;
        load8Fn = &rpp_load8_f32_to_f32_mirror_avx;
    }
    if(verticalFlag == 1) {
        vFactor += (roiPtr->xywhROI.roiHeight - 1) * srcDescPtr->strides.hStride;
        hStrideSrcIncrement = -srcDescPtr->strides.hStride;
    }
    srcPtrChannel = srcPtr + vFactor + hFactor;

    Rpp32s srcPtrIncrement = (horizontalFlag)? -vectorIncrement : vectorIncrement;
    Rpp32u hFlipFactor = (vectorIncrement - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerChannel = (horizontalFlag)? -vectorIncrementPerChannel : vectorIncrementPerChannel;
    Rpp32u hFlipFactorPerChannel = (vectorIncrementPerChannel - 1) * horizontalFlag;
    Rpp32s srcPtrIncrementPerRGB = (horizontalFlag) ? -3 : 3;
    Rpp32s srcPtrIncrementPerPixel = (horizontalFlag) ? -1 : 1;

    if (!(horizontalFlag | verticalFlag) && (srcDescPtr->layout == dstDescPtr->layout)) {
        Rpp32u copyLengthInBytes = bufferLength * sizeof(Rpp32f);
        for(int c = 0; c < layoutParams.channelParam; c++) {
            Rpp32f *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                Rpp32u numFloats = bufferLength;
                Rpp32u vectorCount = numFloats / 8;
                Rpp32u remainder = numFloats % 8;
                
                Rpp32f *src = srcPtrRow;
                Rpp32f *dst = dstPtrRow;
                
                for(Rpp32u v = 0; v < vectorCount; v++) {
                    __m256 data = _mm256_loadu_ps(src);
                    _mm256_storeu_ps(dst, data);
                    src += 8;
                    dst += 8;
                }
                
                for(Rpp32u r = 0; r < remainder; r++) {
                    *dst++ = *src++;
                }
                
                srcPtrRow += srcDescPtr->strides.hStride;
                dstPtrRow += dstDescPtr->strides.hStride;
            }
            srcPtrChannel += srcDescPtr->strides.cStride;
            dstPtrChannel += dstDescPtr->strides.cStride;
        }
    }
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == NHWC) && (dstDescPtr->layout == NCHW)) {
        Rpp32f *srcPtrRow = srcPtrChannel;
        Rpp32f *dstPtrRowR = dstPtrChannel, *dstPtrRowG = dstPtrRowR + dstDescPtr->strides.cStride;
        Rpp32f *dstPtrRowB = dstPtrRowG + dstDescPtr->strides.cStride;
        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
            Rpp32f *srcPtrTemp = srcPtrRow, *dstPtrTempR = dstPtrRowR, *dstPtrTempG = dstPtrRowG, *dstPtrTempB = dstPtrRowB;
            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement) {
                __m256 p[6];
                load24FnPkdPln(srcPtrTemp, p);
                rpp_store24_f32pln3_to_f32pln3_avx(dstPtrTempR, dstPtrTempG, dstPtrTempB, p);
                srcPtrTemp += srcPtrIncrement;
                dstPtrTempR += vectorIncrementPerChannel;
                dstPtrTempG += vectorIncrementPerChannel;
                dstPtrTempB += vectorIncrementPerChannel;
            }
            if (horizontalFlag) srcPtrTemp += hFlipFactor - 2;
            else srcPtrTemp += hFlipFactor;
            for (; vectorLoopCount < bufferLength; vectorLoopCount += 3) {
                *dstPtrTempR++ = srcPtrTemp[0];
                *dstPtrTempG++ = srcPtrTemp[1];
                *dstPtrTempB++ = srcPtrTemp[2];
                srcPtrTemp += srcPtrIncrementPerRGB;
            }
            srcPtrRow += hStrideSrcIncrement;
            dstPtrRowR += dstDescPtr->strides.hStride;
            dstPtrRowG += dstDescPtr->strides.hStride;
            dstPtrRowB += dstDescPtr->strides.hStride;
        }
    }
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == NCHW) && (dstDescPtr->layout == NHWC)) {
        Rpp32f *srcPtrRowR = srcPtrChannel, *srcPtrRowG = srcPtrRowR + srcDescPtr->strides.cStride;
        Rpp32f *srcPtrRowB = srcPtrRowG + srcDescPtr->strides.cStride, *dstPtrRow = dstPtrChannel;
        for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
            Rpp32f *srcPtrTempR = srcPtrRowR, *srcPtrTempG = srcPtrRowG, *srcPtrTempB = srcPtrRowB, *dstPtrTemp = dstPtrRow;
            int vectorLoopCount = 0;
            for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel) {
                __m256 p[6];
                load24FnPlnPln(srcPtrTempR, srcPtrTempG, srcPtrTempB, p);
                rpp_store24_f32pln3_to_f32pkd3_avx(dstPtrTemp, p);
                srcPtrTempR += srcPtrIncrementPerChannel;
                srcPtrTempG += srcPtrIncrementPerChannel;
                srcPtrTempB += srcPtrIncrementPerChannel;
                dstPtrTemp += vectorIncrement;
            }
            srcPtrTempR += hFlipFactorPerChannel;
            srcPtrTempG += hFlipFactorPerChannel;
            srcPtrTempB += hFlipFactorPerChannel;
            for (; vectorLoopCount < bufferLength; vectorLoopCount++) {
                dstPtrTemp[0] = *srcPtrTempR++;
                dstPtrTemp[1] = *srcPtrTempG++;
                dstPtrTemp[2] = *srcPtrTempB++;
                dstPtrTemp += 3;
            }
            srcPtrRowR += hStrideSrcIncrement;
            srcPtrRowG += hStrideSrcIncrement;
            srcPtrRowB += hStrideSrcIncrement;
            dstPtrRow += dstDescPtr->strides.hStride;
        }
    }
    else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == NHWC) && (dstDescPtr->layout == NHWC)) {
        // Fast path for vertical-only flip: use memcpy per row
        if (!horizontalFlag && verticalFlag) {
            Rpp32u copyLengthInBytes = bufferLength * sizeof(Rpp32f);
            Rpp32f *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                memcpy(dstPtrRow, srcPtrRow, copyLengthInBytes);
                srcPtrRow += hStrideSrcIncrement;
                dstPtrRow += dstDescPtr->strides.hStride;
            }
        }
        // SIMD path for horizontal or both flips
        else {
            Rpp32f *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                Rpp32f *srcPtrTemp = srcPtrRow, *dstPtrTemp = dstPtrRow;
                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrement) {
                    __m256 p[6];
                    load24FnPkdPln(srcPtrTemp, p);
                    rpp_store24_f32pln3_to_f32pkd3_avx(dstPtrTemp, p);
                    srcPtrTemp += srcPtrIncrement;
                    dstPtrTemp += vectorIncrement;
                }
                if (horizontalFlag) srcPtrTemp += hFlipFactor - 2;
                else srcPtrTemp += hFlipFactor;
                for (; vectorLoopCount < bufferLength; vectorLoopCount += 3) {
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
    }
    else {
        Rpp32u alignedLength = (bufferLength / 8) * 8;
        for(int c = 0; c < layoutParams.channelParam; c++) {
            Rpp32f *srcPtrRow = srcPtrChannel, *dstPtrRow = dstPtrChannel;
            for(int i = 0; i < roiPtr->xywhROI.roiHeight; i++) {
                Rpp32f *srcPtrTemp = srcPtrRow, *dstPtrTemp = dstPtrRow;
                int vectorLoopCount = 0;
                for (; vectorLoopCount < alignedLength; vectorLoopCount += vectorIncrementPerChannel) {
                    __m256 p[2];
                    load8Fn(srcPtrTemp, p);
                    rpp_store8_f32_to_f32_avx(dstPtrTemp, p);
                    srcPtrTemp += srcPtrIncrementPerChannel;
                    dstPtrTemp += vectorIncrementPerChannel;
                }
                srcPtrTemp += hFlipFactorPerChannel;
                for (; vectorLoopCount < bufferLength; vectorLoopCount++) {
                    *dstPtrTemp++ = *srcPtrTemp;
                    srcPtrTemp += srcPtrIncrementPerPixel;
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

vector<Mat> loadBatchImages(const string& directory, int& batchSize,
                           int& maxWidth, int& maxHeight, bool isColor) {
    vector<Mat> images;
    DIR* dir;
    struct dirent* entry;

    maxWidth = 0; maxHeight = 0;

    if ((dir = opendir(directory.c_str())) == NULL) {
        cerr << "Could not open directory: " << directory << endl;
        return images;
    }

    while ((entry = readdir(dir)) != NULL) {
        string filename = entry->d_name;
        if (filename == "." || filename == "..") continue;

        string ext = filename.substr(filename.find_last_of(".") + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext != "jpg" && ext != "jpeg" && ext != "png" && ext != "bmp" && ext != "tiff")
            continue;

        string filePath = directory + "/" + filename;
        Mat img = imread(filePath, isColor ? IMREAD_COLOR : IMREAD_GRAYSCALE);

        if (!img.empty()) {
            maxWidth = max(maxWidth, img.cols);
            maxHeight = max(maxHeight, img.rows);
            images.push_back(std::move(img));
        }
    }

    closedir(dir);
    batchSize = images.size();
    return images;
}

// ============================================
// Helper Functions for RPP
// ============================================
void initializeDescriptorsAndRoi_U8(const Mat& img, RpptDesc& srcDesc,
                                    RpptDesc& dstDesc, RpptROI& roi) {
    int channels = img.channels();
    roi.xywhROI.xy.x = 0; roi.xywhROI.xy.y = 0;
    roi.xywhROI.roiWidth = img.cols; roi.xywhROI.roiHeight = img.rows;
    srcDesc.h = dstDesc.h = img.rows; srcDesc.w = dstDesc.w = img.cols;
    srcDesc.c = dstDesc.c = channels; srcDesc.n = dstDesc.n = 1;

    if (channels == 3) {
        srcDesc.layout = dstDesc.layout = NHWC;
        srcDesc.strides.hStride = dstDesc.strides.hStride = img.cols * channels;
        srcDesc.strides.wStride = dstDesc.strides.wStride = channels;
        srcDesc.strides.cStride = dstDesc.strides.cStride = 1;
    } else {
        srcDesc.layout = dstDesc.layout = NCHW;
        srcDesc.strides.hStride = dstDesc.strides.hStride = img.cols;
        srcDesc.strides.wStride = dstDesc.strides.wStride = 1;
        srcDesc.strides.cStride = dstDesc.strides.cStride = img.cols * img.rows;
    }
}

void initializeDescriptorsAndRoi_F32(const Mat& img, RpptDesc& srcDesc,
                                     RpptDesc& dstDesc, RpptROI& roi) {
    int channels = img.channels();
    roi.xywhROI.xy.x = 0; roi.xywhROI.xy.y = 0;
    roi.xywhROI.roiWidth = img.cols; roi.xywhROI.roiHeight = img.rows;
    srcDesc.h = dstDesc.h = img.rows; srcDesc.w = dstDesc.w = img.cols;
    srcDesc.c = dstDesc.c = channels; srcDesc.n = dstDesc.n = 1;

    if (channels == 3) {
        srcDesc.layout = dstDesc.layout = NHWC;
        srcDesc.strides.hStride = dstDesc.strides.hStride = img.cols * channels;
        srcDesc.strides.wStride = dstDesc.strides.wStride = channels;
        srcDesc.strides.cStride = dstDesc.strides.cStride = 1;
    } else {
        srcDesc.layout = dstDesc.layout = NCHW;
        srcDesc.strides.hStride = dstDesc.strides.hStride = img.cols;
        srcDesc.strides.wStride = dstDesc.strides.wStride = 1;
        srcDesc.strides.cStride = dstDesc.strides.cStride = img.cols * img.rows;
    }
}

// ============================================
// OpenCV Benchmark Functions
// ============================================
void benchmarkOpenCV_U8(const vector<Mat>& imgs, int flipCode, const char* name) {
    vector<Mat> output(imgs.size());
    int optimalThreads = min((int)imgs.size(), omp_get_num_procs());

    omp_set_dynamic(0);
    for(int warmup = 0; warmup < 20; warmup++) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (size_t j = 0; j < imgs.size(); j++)
            flip(imgs[j], output[j], flipCode);
    }

    auto start = high_resolution_clock::now();
    for (int i = 0; i < 100; i++) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (size_t j = 0; j < imgs.size(); j++)
            flip(imgs[j], output[j], flipCode);
    }
    auto end = high_resolution_clock::now();

    cout << "OpenCV U8   " << name << ": "
         << duration_cast<microseconds>(end - start).count() / 100000.0 << " ms" << endl;
}

void benchmarkOpenCV_F32(const vector<Mat>& imgs, int flipCode, const char* name) {
    vector<Mat> output(imgs.size());
    int optimalThreads = min((int)imgs.size(), omp_get_num_procs());

    omp_set_dynamic(0);
    for(int warmup = 0; warmup < 20; warmup++) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (size_t j = 0; j < imgs.size(); j++)
            flip(imgs[j], output[j], flipCode);
    }

    auto start = high_resolution_clock::now();
    for (int i = 0; i < 100; i++) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (size_t j = 0; j < imgs.size(); j++)
            flip(imgs[j], output[j], flipCode);
    }
    auto end = high_resolution_clock::now();

    cout << "OpenCV F32  " << name << ": "
         << duration_cast<microseconds>(end - start).count() / 100000.0 << " ms" << endl;
}

// ============================================
// RPP Benchmark Functions
// ============================================
void benchmarkRPP_U8(const vector<Mat>& imgs, int h, int v, const char* name) {
    int batchSize = imgs.size();
    if (batchSize == 0) return;

    vector<Mat> output(batchSize);
    for (int i = 0; i < batchSize; ++i)
        output[i] = Mat(imgs[i].rows, imgs[i].cols, imgs[i].type());

    vector<RpptDesc> srcDescs(batchSize), dstDescs(batchSize);
    vector<RpptROI> rois(batchSize);
    vector<RppLayoutParams> layoutParams(batchSize);

    for (int i = 0; i < batchSize; ++i) {
        initializeDescriptorsAndRoi_U8(imgs[i], srcDescs[i], dstDescs[i], rois[i]);
        layoutParams[i].bufferMultiplier = srcDescs[i].c;
        layoutParams[i].channelParam = (srcDescs[i].layout == NCHW) ? srcDescs[i].c : 1;
    }

    int optimalThreads = min((int)batchSize, omp_get_num_procs());

    omp_set_dynamic(0);
    for(int warmup = 0; warmup < 20; warmup++) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (int i = 0; i < batchSize; ++i)
            flip_u8_u8_host((Rpp8u*)imgs[i].data, &srcDescs[i], (Rpp8u*)output[i].data, &dstDescs[i],
                           h, v, &rois[i], XYWH, layoutParams[i]);
    }

    auto start = high_resolution_clock::now();
    for (int k = 0; k < 100; ++k) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (int i = 0; i < batchSize; ++i)
            flip_u8_u8_host((Rpp8u*)imgs[i].data, &srcDescs[i], (Rpp8u*)output[i].data, &dstDescs[i],
                           h, v, &rois[i], XYWH, layoutParams[i]);
    }
    auto end = high_resolution_clock::now();

    cout << "RPP U8      " << name << ": "
         << duration_cast<microseconds>(end - start).count() / 100000.0 << " ms" << endl;
}

void benchmarkRPP_F32(const vector<Mat>& imgs, int h, int v, const char* name) {
    int batchSize = imgs.size();
    if (batchSize == 0) return;

    vector<Mat> output(batchSize);
    for (int i = 0; i < batchSize; ++i)
        output[i] = Mat(imgs[i].rows, imgs[i].cols, imgs[i].type());

    vector<RpptDesc> srcDescs(batchSize), dstDescs(batchSize);
    vector<RpptROI> rois(batchSize);
    vector<RppLayoutParams> layoutParams(batchSize);

    for (int i = 0; i < batchSize; ++i) {
        initializeDescriptorsAndRoi_F32(imgs[i], srcDescs[i], dstDescs[i], rois[i]);
        layoutParams[i].bufferMultiplier = srcDescs[i].c;
        layoutParams[i].channelParam = (srcDescs[i].layout == NCHW) ? srcDescs[i].c : 1;
    }

    int optimalThreads = min((int)batchSize, omp_get_num_procs());

    omp_set_dynamic(0);
    for(int warmup = 0; warmup < 20; warmup++) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (int i = 0; i < batchSize; ++i)
            flip_f32_f32_host((Rpp32f*)imgs[i].data, &srcDescs[i], (Rpp32f*)output[i].data, &dstDescs[i],
                             h, v, &rois[i], XYWH, layoutParams[i]);
    }

    auto start = high_resolution_clock::now();
    for (int k = 0; k < 100; ++k) {
        #pragma omp parallel for num_threads(optimalThreads) schedule(static)
        for (int i = 0; i < batchSize; ++i)
            flip_f32_f32_host((Rpp32f*)imgs[i].data, &srcDescs[i], (Rpp32f*)output[i].data, &dstDescs[i],
                             h, v, &rois[i], XYWH, layoutParams[i]);
    }
    auto end = high_resolution_clock::now();

    cout << "RPP F32     " << name << ": "
         << duration_cast<microseconds>(end - start).count() / 100000.0 << " ms" << endl;
}

// ============================================
// Main Benchmark
// ============================================
int main() {
    int batchSizeGray = 0, maxWidthGray = 0, maxHeightGray = 0;
    int batchSizeRGB = 0, maxWidthRGB = 0, maxHeightRGB = 0;

    vector<Mat> imgsGray_u8 = loadBatchImages(IMAGE_PATH, batchSizeGray, maxWidthGray, maxHeightGray, false);
    vector<Mat> imgsRGB_u8 = loadBatchImages(IMAGE_PATH, batchSizeRGB, maxWidthRGB, maxHeightRGB, true);

    if (imgsGray_u8.empty() && imgsRGB_u8.empty()) {
        cerr << "No images found!" << endl;
        return -1;
    }

    vector<Mat> imgsGray_f32, imgsRGB_f32;
    for (const auto& img : imgsGray_u8) { Mat f32; img.convertTo(f32, CV_32F); imgsGray_f32.push_back(f32); }
    for (const auto& img : imgsRGB_u8) { Mat f32; img.convertTo(f32, CV_32F); imgsRGB_f32.push_back(f32); }

    cout << "========================================" << endl;
    cout << "   RPP vs OpenCV FLIP BENCHMARK" << endl;
    cout << "   Using Production RPP Code" << endl;
    cout << "========================================" << endl;

    if (!imgsGray_u8.empty()) {
        cout << "\n=== GRAYSCALE (U8) ===" << endl;
        cout << "Loaded " << batchSizeGray << " images (" << maxWidthGray << "x" << maxHeightGray << ")" << endl;
        cout << "\n--- Horizontal Flip ---" << endl;
        benchmarkOpenCV_U8(imgsGray_u8, 1, "Horiz");
        benchmarkRPP_U8(imgsGray_u8, 1, 0, "Horiz");
        cout << "\n--- Vertical Flip ---" << endl;
        benchmarkOpenCV_U8(imgsGray_u8, 0, "Vert ");
        benchmarkRPP_U8(imgsGray_u8, 0, 1, "Vert ");
        cout << "\n--- Both Flips ---" << endl;
        benchmarkOpenCV_U8(imgsGray_u8, -1, "Both ");
        benchmarkRPP_U8(imgsGray_u8, 1, 1, "Both ");
    }

    if (!imgsRGB_u8.empty()) {
        cout << "\n=== RGB (U8) ===" << endl;
        cout << "Loaded " << batchSizeRGB << " images (" << maxWidthRGB << "x" << maxHeightRGB << ")" << endl;
        cout << "\n--- Horizontal Flip ---" << endl;
        benchmarkOpenCV_U8(imgsRGB_u8, 1, "Horiz");
        benchmarkRPP_U8(imgsRGB_u8, 1, 0, "Horiz");
        cout << "\n--- Vertical Flip ---" << endl;
        benchmarkOpenCV_U8(imgsRGB_u8, 0, "Vert ");
        benchmarkRPP_U8(imgsRGB_u8, 0, 1, "Vert ");
        cout << "\n--- Both Flips ---" << endl;
        benchmarkOpenCV_U8(imgsRGB_u8, -1, "Both ");
        benchmarkRPP_U8(imgsRGB_u8, 1, 1, "Both ");
    }

    if (!imgsGray_f32.empty()) {
        cout << "\n=== GRAYSCALE (F32) ===" << endl;
        cout << "Loaded " << batchSizeGray << " images (" << maxWidthGray << "x" << maxHeightGray << ")" << endl;
        cout << "\n--- Horizontal Flip ---" << endl;
        benchmarkOpenCV_F32(imgsGray_f32, 1, "Horiz");
        benchmarkRPP_F32(imgsGray_f32, 1, 0, "Horiz");
        cout << "\n--- Vertical Flip ---" << endl;
        benchmarkOpenCV_F32(imgsGray_f32, 0, "Vert ");
        benchmarkRPP_F32(imgsGray_f32, 0, 1, "Vert ");
        cout << "\n--- Both Flips ---" << endl;
        benchmarkOpenCV_F32(imgsGray_f32, -1, "Both ");
        benchmarkRPP_F32(imgsGray_f32, 1, 1, "Both ");
    }

    if (!imgsRGB_f32.empty()) {
        cout << "\n=== RGB (F32) ===" << endl;
        cout << "Loaded " << batchSizeRGB << " images (" << maxWidthRGB << "x" << maxHeightRGB << ")" << endl;
        cout << "\n--- Horizontal Flip ---" << endl;
        benchmarkOpenCV_F32(imgsRGB_f32, 1, "Horiz");
        benchmarkRPP_F32(imgsRGB_f32, 1, 0, "Horiz");
        cout << "\n--- Vertical Flip ---" << endl;
        benchmarkOpenCV_F32(imgsRGB_f32, 0, "Vert ");
        benchmarkRPP_F32(imgsRGB_f32, 0, 1, "Vert ");
        cout << "\n--- Both Flips ---" << endl;
        benchmarkOpenCV_F32(imgsRGB_f32, -1, "Both ");
        benchmarkRPP_F32(imgsRGB_f32, 1, 1, "Both ");
    }

    cout << "\n========================================" << endl;
    cout << "   BENCHMARK COMPLETE!" << endl;
    cout << "========================================" << endl;

    return 0;
}
