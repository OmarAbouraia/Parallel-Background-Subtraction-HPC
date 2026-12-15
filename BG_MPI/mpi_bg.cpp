// ============================================================================
//  mpi_bg.cpp  -  MPI version of background subtraction (Lujayn)
//  Compiled as native C++ (no /clr), so timings are real.
//
//  main.cpp (already written) does: MPI_Init, load frames on rank 0,
//  warm-up, timing with barriers, saving on rank 0, MPI_Finalize.
//  This file does the parallel work, inside mpiCompute():
//
//    Step 1  MPI_Bcast    rank 0 sends width, height, M and TH to everyone
//    Step 2  split        every rank computes the same counts/displacements
//                         (first N % p ranks get one extra pixel)
//    Step 3  MPI_Scatterv rank 0 sends each rank its block of pixels
//                         (with ALL M frames of those pixels)
//    Step 4  compute      each rank: background (mean) + M masks of its pixels
//    Step 5  MPI_Gatherv  rank 0 collects the background and the masks
//    Step 6  timing       MPI_Wtime: total time and compute-only time
//
//  Why ONE Scatterv is enough: the frames are stored PIXEL-MAJOR
//      data[p * M + f] = gray value of pixel p in frame f
//  so pixels [start, start + count) together with all their M frames are ONE
//  contiguous piece of memory:  offset = start * M,  length = count * M.
//  That is why the frame/mask counts and displacements are multiplied by M,
//  while the background (one float per pixel) uses plain pixel counts.
//  The masks come back in exactly the same pixel-major layout the sequential
//  version produces, so the saved PNGs are identical.
// ============================================================================
#include "mpi_bg.h"
#include <mpi.h>
#include <climits>
#include <cstdio>
#include <vector>

void mpiCompute(const FrameSet& fsRoot, int threshold,
                float* background, unsigned char* masks,
                int rank, int size)
{
    const int ROOT = 0;

    // Labels the printed timing line ("warm-up", "run 1", ...). Only used for
    // printing; it does not affect the result.
    static int callNumber = 0;

    double tTotalStart = MPI_Wtime();

    // ------------------------------------------------------------------------
    // Step 1: broadcast the problem size and threshold.
    // Only rank 0 loaded the frames, so only rank 0 knows width, height and M
    // (fsRoot is empty on the other ranks). Pack them into one array and send
    // it with ONE MPI_Bcast instead of four.
    // ------------------------------------------------------------------------
    int params[4] = { 0, 0, 0, 0 };
    if (rank == ROOT)
    {
        params[0] = fsRoot.width;
        params[1] = fsRoot.height;
        params[2] = fsRoot.numFrames;
        params[3] = threshold;
    }
    MPI_Bcast(params, 4, MPI_INT, ROOT, MPI_COMM_WORLD);

    const int width     = params[0];
    const int height    = params[1];
    const int M         = params[2];     // number of frames
    const float th      = (float)params[3];
    const int numPixels = width * height;

    // MPI counts are int: the biggest block (all pixels x all frames) must fit.
    if ((long long)numPixels * M > INT_MAX)
    {
        if (rank == ROOT)
            std::fprintf(stderr, "[ERROR] %d x %d x %d frames is too big for int MPI counts\n",
                         width, height, M);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // ------------------------------------------------------------------------
    // Step 2: decide which pixels each rank gets (block distribution).
    // N = numPixels, p = size. Every rank gets N / p pixels and the first
    // N % p ranks get ONE extra pixel, so any image size and any process count
    // works and no pixel is lost. Example: N = 10, p = 4 -> 3, 3, 2, 2.
    // Every rank computes the same tables itself (no communication needed).
    //
    //   pixelCount[r], pixelStart[r]  in PIXELS  -> used for the background
    //   dataCount[r],  dataStart[r]   = pixels * M (bytes) -> frames and masks
    // ------------------------------------------------------------------------
    std::vector<int> pixelCount(size), pixelStart(size);
    std::vector<int> dataCount(size),  dataStart(size);

    const int basePixels = numPixels / size;
    const int extra      = numPixels % size;
    int start = 0;
    for (int r = 0; r < size; r++)
    {
        pixelCount[r] = basePixels + (r < extra ? 1 : 0);
        pixelStart[r] = start;
        dataCount[r]  = pixelCount[r] * M;   // this rank's pixels with all M frames
        dataStart[r]  = start * M;           // offset of the block in data / masks
        start += pixelCount[r];
    }

    const int myPixels = pixelCount[rank];
    const int myBytes  = dataCount[rank];

    // ------------------------------------------------------------------------
    // Where this rank's block lives.
    // Rank 0 already holds everything, so it works DIRECTLY inside the big
    // arrays (MPI_IN_PLACE below): no copy of its own block, no extra memory.
    // The other ranks allocate local buffers just for their block.
    // ------------------------------------------------------------------------
    std::vector<unsigned char> localFrames, localMasks;
    std::vector<float>         localBackground;

    const unsigned char* myFrames;   // my pixels x M frames (input)
    float*               myBg;       // my pixels (output)
    unsigned char*       myMasks;    // my pixels x M masks (output)

    if (rank == ROOT)
    {
        myFrames = fsRoot.data + dataStart[ROOT];   // = fsRoot.data (block 0)
        myBg     = background  + pixelStart[ROOT];
        myMasks  = masks       + dataStart[ROOT];
    }
    else
    {
        localFrames.resize(myBytes);
        localBackground.resize(myPixels);
        localMasks.resize(myBytes);
        myFrames = localFrames.data();
        myBg     = localBackground.data();
        myMasks  = localMasks.data();
    }

    // ------------------------------------------------------------------------
    // Step 3: scatter the frame data.
    // Rank 0 sends dataCount[r] bytes starting at dataStart[r] to rank r.
    // Root uses MPI_IN_PLACE: its own block stays where it is.
    // (sendbuf / counts / displs are only read on the root.)
    // ------------------------------------------------------------------------
    if (rank == ROOT)
        MPI_Scatterv(fsRoot.data, dataCount.data(), dataStart.data(), MPI_UNSIGNED_CHAR,
                     MPI_IN_PLACE, myBytes, MPI_UNSIGNED_CHAR, ROOT, MPI_COMM_WORLD);
    else
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_UNSIGNED_CHAR,
                     localFrames.data(), myBytes, MPI_UNSIGNED_CHAR, ROOT, MPI_COMM_WORLD);

    // ------------------------------------------------------------------------
    // Step 4: local computation (no communication).
    // Same formulas as the sequential version, so results are bit-identical:
    //   - background: INTEGER sum of the M values, then ONE float division
    //     (an integer sum is exact, so the split doesn't change the result)
    //   - mask: float |B - value|, strictly greater than TH -> 255, else 0
    // Local pixel i is global pixel pixelStart[rank] + i; its M values are at
    // myFrames[i * M ... i * M + M - 1] (pixel-major, same as globally).
    // ------------------------------------------------------------------------
    double tComputeStart = MPI_Wtime();

    for (int i = 0; i < myPixels; i++)
    {
        const size_t base = (size_t)i * M;   // size_t: avoid int overflow
        const unsigned char* history = myFrames + base;

        // 4a. background = mean of the pixel over all M frames
        unsigned int sum = 0;                // int sum, NOT unsigned char
        for (int f = 0; f < M; f++)
            sum += history[f];
        const float b = (float)sum / (float)M;
        myBg[i] = b;

        // 4b. one mask value per frame (all M masks)
        for (int f = 0; f < M; f++)
        {
            float d = b - (float)history[f];
            if (d < 0) d = -d;
            myMasks[base + f] = (d > th) ? 255 : 0;
        }
    }

    double computeSec = MPI_Wtime() - tComputeStart;

    // ------------------------------------------------------------------------
    // Step 5: gather the results on rank 0.
    // Background: one float per pixel -> pixel counts/displacements.
    // Masks: pixel-major like the frames -> counts/displacements x M, so they
    // land in exactly the layout the sequential version produces.
    // Root uses MPI_IN_PLACE: its own part was written there directly.
    // ------------------------------------------------------------------------
    if (rank == ROOT)
    {
        MPI_Gatherv(MPI_IN_PLACE, myPixels, MPI_FLOAT,
                    background, pixelCount.data(), pixelStart.data(), MPI_FLOAT,
                    ROOT, MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, myBytes, MPI_UNSIGNED_CHAR,
                    masks, dataCount.data(), dataStart.data(), MPI_UNSIGNED_CHAR,
                    ROOT, MPI_COMM_WORLD);
    }
    else
    {
        MPI_Gatherv(localBackground.data(), myPixels, MPI_FLOAT,
                    nullptr, nullptr, nullptr, MPI_FLOAT, ROOT, MPI_COMM_WORLD);
        MPI_Gatherv(localMasks.data(), myBytes, MPI_UNSIGNED_CHAR,
                    nullptr, nullptr, nullptr, MPI_UNSIGNED_CHAR, ROOT, MPI_COMM_WORLD);
    }

    double totalSec = MPI_Wtime() - tTotalStart;

    // ------------------------------------------------------------------------
    // Step 6: report the timing (rank 0 prints one line).
    // The slowest rank decides when the work is done, so take the MAX over
    // all ranks. Communication = total - compute.
    // (main.cpp also times the whole call with barriers for the RESULT line.)
    // ------------------------------------------------------------------------
    double localTimes[2] = { totalSec, computeSec };
    double maxTimes[2]   = { 0.0, 0.0 };
    MPI_Reduce(localTimes, maxTimes, 2, MPI_DOUBLE, MPI_MAX, ROOT, MPI_COMM_WORLD);

    if (rank == ROOT)
    {
        char label[32];
        if (callNumber == 0) std::snprintf(label, sizeof(label), "warm-up");
        else                 std::snprintf(label, sizeof(label), "run %d", callNumber);
        std::printf("[MPI TIME] %-8s p=%d  total %.3f ms  compute %.3f ms  communication %.3f ms\n",
                    label, size, maxTimes[0] * 1000.0, maxTimes[1] * 1000.0,
                    (maxTimes[0] - maxTimes[1]) * 1000.0);
        std::fflush(stdout);
    }
    callNumber++;

    // Local buffers (std::vector) are freed automatically when we return.
}
