/*
 * jacobi_poisson_1d_fork.c
 * Implementación paralela con fork() y memoria compartida POSIX
 * Compilar: gcc -O2 -o jacobi_fork jacobi_poisson_1d_fork.c -lm -lrt
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <semaphore.h>
#include <time.h>
#include <fcntl.h>

#define A_BOUND  0.0
#define B_BOUND  1.0
#define UA       0.0
#define UB       0.0
#define TOL      1.0e-6
#define MAX_ITER 10000000

double exact(double x) { return x * (x - 1.0) * exp(x); }
double force(double x) { return -x * (x + 3.0) * exp(x); }

/* Región de memoria compartida entre procesos */
typedef struct {
    int    converged;
    int    iter_count;
    double rms_res;
    int    workers_done;   /* contador de procesos que terminaron la iteración */
    sem_t  sem_start;      /* padre autoriza inicio de nueva iteración */
    sem_t  sem_done;       /* hijo señala que terminó su segmento */
} SharedControl;

int main(int argc, char *argv[]) {
    int k          = (argc > 1) ? atoi(argv[1]) : 7;
    int num_procs  = (argc > 2) ? atoi(argv[2]) : 4;
    int n          = (1 << k) + 1;
    double h       = (B_BOUND - A_BOUND) / (n - 1);

    printf("=== Jacobi Poisson 1D — Fork (procesos) ===\n");
    printf("k=%d  n=%d  procesos=%d  tol=%.1e\n\n", k, n, num_procs, TOL);

    /* ----- Crear memoria compartida para arrays u, u_new, f, control ----- */
    size_t arr_size = n * sizeof(double);

    double *u     = mmap(NULL, arr_size, PROT_READ|PROT_WRITE,
                         MAP_SHARED|MAP_ANONYMOUS, -1, 0);
    double *u_new = mmap(NULL, arr_size, PROT_READ|PROT_WRITE,
                         MAP_SHARED|MAP_ANONYMOUS, -1, 0);
    double *f     = mmap(NULL, arr_size, PROT_READ|PROT_WRITE,
                         MAP_SHARED|MAP_ANONYMOUS, -1, 0);
    double *diag  = mmap(NULL, arr_size, PROT_READ|PROT_WRITE,
                         MAP_SHARED|MAP_ANONYMOUS, -1, 0);
    double *off   = mmap(NULL, arr_size, PROT_READ|PROT_WRITE,
                         MAP_SHARED|MAP_ANONYMOUS, -1, 0);
    /* Residuales parciales de cada proceso */
    double *partial_rms = mmap(NULL, num_procs*sizeof(double),
                               PROT_READ|PROT_WRITE,
                               MAP_SHARED|MAP_ANONYMOUS, -1, 0);

    SharedControl *ctrl = mmap(NULL, sizeof(SharedControl),
                               PROT_READ|PROT_WRITE,
                               MAP_SHARED|MAP_ANONYMOUS, -1, 0);

    /* Inicializar datos */
    for (int i = 0; i < n; i++) {
        double x_i = A_BOUND + i * h;
        f[i]    = (i==0) ? UA : (i==n-1) ? UB : force(x_i);
        diag[i] = (i==0||i==n-1) ? 1.0 : 2.0/(h*h);
        off[i]  = (i==0||i==n-1) ? 0.0 : -1.0/(h*h);
        u[i]    = 0.0;
        u_new[i]= 0.0;
    }
    u[0] = u_new[0] = UA;
    u[n-1] = u_new[n-1] = UB;

    ctrl->converged    = 0;
    ctrl->iter_count   = 0;
    ctrl->rms_res      = 0.0;
    ctrl->workers_done = 0;
    sem_init(&ctrl->sem_start, 1, 0);  /* pshared=1: entre procesos */
    sem_init(&ctrl->sem_done,  1, 0);

    int chunk = (n + num_procs - 1) / num_procs;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    /* ----- Fork de procesos trabajadores ----- */
    pid_t pids[num_procs];
    for (int p = 0; p < num_procs; p++) {
        pids[p] = fork();
        if (pids[p] == 0) {
            /* ===== PROCESO HIJO ===== */
            int start = p * chunk;
            int end   = (start + chunk < n) ? start + chunk : n;

            while (1) {
                /* Esperar autorización del padre */
                sem_wait(&ctrl->sem_start);
                if (ctrl->converged) break;

                /* Actualizar nodos asignados */
                double local_rms = 0.0;
                for (int i = start; i < end; i++) {
                    if (i == 0 || i == n-1) {
                        u_new[i] = f[i];
                        continue;
                    }
                    u_new[i] = (f[i] - off[i]*(u[i-1]+u[i+1])) / diag[i];
                    double r = diag[i]*u_new[i] + off[i]*(u_new[i-1]+u_new[i+1]) - f[i];
                    local_rms += r*r;
                }
                partial_rms[p] = local_rms;

                /* Señalar que terminé */
                sem_post(&ctrl->sem_done);
            }
            exit(0);
        }
    }

    /* ===== PROCESO PADRE: orquestador ===== */
    while (!ctrl->converged && ctrl->iter_count < MAX_ITER) {
        /* Lanzar todos los trabajadores */
        for (int p = 0; p < num_procs; p++)
            sem_post(&ctrl->sem_start);

        /* Esperar que todos terminen */
        for (int p = 0; p < num_procs; p++)
            sem_wait(&ctrl->sem_done);

        /* Agregar residuales y verificar convergencia */
        double total_rms = 0.0;
        for (int p = 0; p < num_procs; p++)
            total_rms += partial_rms[p];
        ctrl->rms_res = sqrt(total_rms / n);
        ctrl->iter_count++;

        /* Swap de buffers: intercambiar punteros (swap de contenido aquí) */
        memcpy(u, u_new, arr_size);  /* en la práctica: usar flip de índice */

        if (ctrl->rms_res <= TOL) {
            ctrl->converged = 1;
            for (int p = 0; p < num_procs; p++)
                sem_post(&ctrl->sem_start);  /* despertar hijos para terminar */
        }
    }

    for (int p = 0; p < num_procs; p++)
        waitpid(pids[p], NULL, 0);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec-t0.tv_sec) + (t1.tv_nsec-t0.tv_nsec)*1e-9;

    double rms_err = 0.0;
    for (int i = 0; i < n; i++) {
        double x_i = A_BOUND + i*h;
        double e   = u[i] - exact(x_i);
        rms_err += e*e;
    }
    printf("Iteraciones: %d\n", ctrl->iter_count);
    printf("Error RMS: %.6e\n", sqrt(rms_err/n));
    printf("Tiempo: %.4f s\n", elapsed);

    sem_destroy(&ctrl->sem_start);
    sem_destroy(&ctrl->sem_done);
    munmap(u, arr_size); munmap(u_new, arr_size);
    munmap(f, arr_size); munmap(diag, arr_size); munmap(off, arr_size);
    munmap(partial_rms, num_procs*sizeof(double));
    munmap(ctrl, sizeof(SharedControl));
    return 0;
}
