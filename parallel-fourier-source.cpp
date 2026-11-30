// veerabhadra sai prasen apuru
#include <stdio.h>

#include <math.h>

#include <mpi.h>

#include <string.h>


#define F_2_PI ((float)(2. * M_PI))

#define THEBOSS 0
#define TAG_SCATTER 'S'
#define TAG_GATHER 'G'

#define BIGSIGNALFILEBIN ((char *)"bigsignal.bin")
#define BIGSIGNALFILEASCII ((char *)"bigsignal.txt")
#define CSVPLOTFILE ((char *)"plot.csv")

#define NUMELEMENTS (1 * 1024 * 1024)
#define MAXPERIODS 100

#define DEBUG false
//#define ASCII
#define BINARY

int NumCpus;
float *BigSums;
float *BigSignal;
int PPSize;
float *PPSums;
float *PPSignal;

void DoOneLocalFourier(int me);
// --- Starting local Fourier transform ---


int main(int argc, char *argv[]) {
// --- MPI initialization complete ---

    MPI_Status status;
    MPI_Init(&argc, &argv);
// --- MPI initialization complete ---

    int me;
    MPI_Comm_size(MPI_COMM_WORLD, &NumCpus);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);

    PPSize = NUMELEMENTS / NumCpus;
    PPSignal = new float[PPSize];
    PPSums = new float[MAXPERIODS];

    if (me == THEBOSS) {
        BigSignal = new float[NUMELEMENTS];
// --- Allocated memory for BigSignal ---

#ifdef ASCII
        FILE *fp = fopen(BIGSIGNALFILEASCII, "r");
        if (fp == NULL) {
            fprintf(stderr, "Cannot open signal file '%s'\n", BIGSIGNALFILEASCII);
            return -1;
        }
        for (int i = 0; i < NUMELEMENTS; i++) {
            float f;
            fscanf(fp, "%f", &f);
            BigSignal[i] = f;
// --- Allocated memory for BigSignal ---

        }
        fclose(fp);
#endif
#ifdef BINARY
        FILE *fp = fopen(BIGSIGNALFILEBIN, "rb");
        if (fp == NULL) {
            fprintf(stderr, "Cannot open signal file '%s'\n", BIGSIGNALFILEBIN);
            return -1;
        }
        fread(BigSignal, sizeof(float), NUMELEMENTS, fp);
        fclose(fp);
#endif
    }

    if (me == THEBOSS)
        BigSums = new float[MAXPERIODS];

    double time0 = MPI_Wtime();

    if (me == THEBOSS) {
        for (int dst = 0; dst < NumCpus; dst++) {
            if (dst == THEBOSS) {
                memcpy(PPSignal, &BigSignal[dst * PPSize], PPSize * sizeof(float));
            } else {
                MPI_Send(&BigSignal[dst * PPSize], PPSize, MPI_FLOAT, dst, TAG_SCATTER, MPI_COMM_WORLD);
            }
        }
    } else {
        MPI_Recv(PPSignal, PPSize, MPI_FLOAT, THEBOSS, TAG_SCATTER, MPI_COMM_WORLD, &status);
    }

    DoOneLocalFourier(me);
// --- Starting local Fourier transform ---


    if (me == THEBOSS) {
        for (int p = 0; p < MAXPERIODS; p++)
            BigSums[p] = PPSums[p];

        float tmpSums[MAXPERIODS];
        for (int src = 1; src < NumCpus; src++) {
            MPI_Recv(tmpSums, MAXPERIODS, MPI_FLOAT, src, TAG_GATHER, MPI_COMM_WORLD, &status);
            for (int p = 0; p < MAXPERIODS; p++)
                BigSums[p] += tmpSums[p];
        }
    } else {
        MPI_Send(PPSums, MAXPERIODS, MPI_FLOAT, THEBOSS, TAG_GATHER, MPI_COMM_WORLD);
    }

    double time1 = MPI_Wtime();

    if (me == THEBOSS) {
        double seconds = time1 - time0;
        double performance = (double)NumCpus * MAXPERIODS * PPSize / seconds / 1e6;
        fprintf(stderr, "%3d processors, %10d elements, %9.2lf mega-sums per second\n",
                NumCpus, NUMELEMENTS, performance);

        FILE *perf = fopen("performance.csv", "a");
        if (perf != NULL) {
            fprintf(perf, "%d,%.2lf\n", NumCpus, performance);
            fclose(perf);
        }

        FILE *fp = fopen(CSVPLOTFILE, "w");
        if (fp != NULL) {
            for (int p = 0; p < MAXPERIODS; p++)
                fprintf(fp, "%6d , %10.2f\n", p, BigSums[p]);
            fclose(fp);
        }
    }

    MPI_Finalize();
// --- Finalizing MPI and exiting ---

    return 0;
}

void DoOneLocalFourier(int me) {
// --- Starting local Fourier transform ---

    if (DEBUG)
        fprintf(stderr, "Node %3d entered DoOneLocalFourier()\n", me);
// --- Starting local Fourier transform ---


    PPSums[0] = 0.0;
    for (int p = 1; p < MAXPERIODS; p++) {
        PPSums[p] = 0.0;
        float omega = F_2_PI / (float)p;
        for (int t = 0; t < PPSize; t++) {
            int element = me * PPSize + t;
            PPSums[p] += PPSignal[t] * sinf(omega * element);
        }
    }
}
