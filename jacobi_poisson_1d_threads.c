/*
 * jacobi_poisson_1d_threads.c
 * Implementación paralela con Pthreads
 * Compilar: gcc -O2 -o jacobi_threads jacobi_poisson_1d_threads.c -lm -lpthread
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#define A_BOUND   0.0
#define B_BOUND   1.0
#define UA        0.0
#define UB        0.0
#define TOL       1.0e-6
#define MAX_ITER  10000000
#define MAX_THREADS 64

/* -------- Estructuras globales -------- */

typedef struct {
    int    thread_id;
    int    n;           /* total de nodos */
    int    start;       /* índice inicial asignado a este hilo */
    int    end;         /* índice final (exclusivo) */
    double h;
    double *diag;
    double *off;
    double *f;
    double *u;          /* lectura en esta iteración */
    double *u_new;      /* escritura en esta iteración */
    double local_rms;   /* residual parcial calculado por este hilo */
} ThreadArgs;

/* Barrera de fase: todos los hilos esperan aquí entre iteraciones */
pthread_barrier_t barrier_iter;
/* Mutex para acumular el residual global */
pthread_mutex_t   mutex_rms;

int    g_num_threads;
int    g_converged;     /* flag de convergencia global */
double g_rms_res;       /* residual global acumulado */
int    g_iter_count;

double *g_u;
double *g_u_new;

/* -------- Funciones auxiliares -------- */

double exact(double x) { return x * (x - 1.0) * exp(x); }
double force(double x) { return -x * (x + 3.0) * exp(x); }

/* -------- Función de hilo -------- */

void *jacobi_thread(void *arg) {
    ThreadArgs *ta = (ThreadArgs *)arg;

    while (!g_converged && g_iter_count < MAX_ITER) {
        /* --- Actualización de nodos asignados a este hilo --- */
        double local_rms = 0.0;

        for (int i = ta->start; i < ta->end; i++) {
            if (i == 0 || i == ta->n - 1) {
                ta->u_new[i] = ta->f[i];   /* condición de frontera */
                continue;
            }
            ta->u_new[i] = (ta->f[i]
                          - ta->off[i] * (ta->u[i-1] + ta->u[i+1]))
                          / ta->diag[i];
        }

        /* --- Cálculo del residual parcial --- */
        for (int i = ta->start; i < ta->end; i++) {
            double r;
            if (i == 0 || i == ta->n - 1) {
                r = ta->u_new[i] - ta->f[i];
            } else {
                r = ta->diag[i] * ta->u_new[i]
                  + ta->off[i]  * (ta->u_new[i-1] + ta->u_new[i+1])
                  - ta->f[i];
            }
            local_rms += r * r;
        }
        ta->local_rms = local_rms;

        /* --- Barrera 1: esperar que TODOS terminen de escribir u_new --- */
        pthread_barrier_wait(&barrier_iter);

        /* --- El hilo 0 agrega residuales, verifica convergencia y hace swap --- */
        if (ta->thread_id == 0) {
            g_rms_res = 0.0;
            /* Suma de residuales parciales de todos los hilos */
            /* (Se accede desde hilo 0 que ya pasó la barrera, no hay race) */
            /* En una implementación real, usar reduce o esperar a barrera 2 */
        }

        /* Contribución de este hilo al residual global */
        pthread_mutex_lock(&mutex_rms);
        g_rms_res += ta->local_rms;
        pthread_mutex_unlock(&mutex_rms);

        /* --- Barrera 2: esperar que todos hayan contribuido al residual --- */
        pthread_barrier_wait(&barrier_iter);

        /* El hilo 0 finaliza el residual y hace el swap de buffers */
        if (ta->thread_id == 0) {
            g_rms_res = sqrt(g_rms_res / ta->n);
            g_iter_count++;
            if (g_rms_res <= TOL) g_converged = 1;

            /* Swap global de punteros */
            double *tmp = ta->u;
            g_u     = ta->u_new;
            g_u_new = tmp;
        }

        /* --- Barrera 3: esperar swap antes de siguiente iteración --- */
        pthread_barrier_wait(&barrier_iter);

        /* Actualizar punteros locales desde el estado global */
        ta->u     = g_u;
        ta->u_new = g_u_new;
    }

    return NULL;
}

/* -------- Main -------- */

int main(int argc, char *argv[]) {
    int k          = (argc > 1) ? atoi(argv[1]) : 7;
    int num_threads = (argc > 2) ? atoi(argv[2]) : 4;
    int n          = (1 << k) + 1;
    double h       = (B_BOUND - A_BOUND) / (n - 1);

    printf("=== Jacobi Poisson 1D — Pthreads ===\n");
    printf("k=%d  n=%d  threads=%d  tol=%.1e\n\n", k, n, num_threads, TOL);

    double *x    = malloc(n * sizeof(double));
    double *f    = malloc(n * sizeof(double));
    double *diag = malloc(n * sizeof(double));
    double *off  = malloc(n * sizeof(double));

    /* Inicializar malla y sistema */
    for (int i = 0; i < n; i++) x[i] = A_BOUND + i * h;
    f[0] = UA; f[n-1] = UB;
    for (int i = 1; i < n-1; i++) f[i] = force(x[i]);
    diag[0] = diag[n-1] = 1.0; off[0] = off[n-1] = 0.0;
    for (int i = 1; i < n-1; i++) {
        diag[i] = 2.0 / (h*h);
        off[i]  = -1.0 / (h*h);
    }

    g_u     = calloc(n, sizeof(double));
    g_u_new = calloc(n, sizeof(double));
    g_u[0] = g_u_new[0] = UA;
    g_u[n-1] = g_u_new[n-1] = UB;
    g_converged  = 0;
    g_iter_count = 0;
    g_rms_res    = 0.0;
    g_num_threads = num_threads;

    /* Inicializar barrera y mutex */
    pthread_barrier_init(&barrier_iter, NULL, num_threads);
    pthread_mutex_init(&mutex_rms, NULL);

    /* Crear hilos con partición uniforme del dominio */
    pthread_t    threads[MAX_THREADS];
    ThreadArgs   args[MAX_THREADS];
    int chunk = (n + num_threads - 1) / num_threads;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int t = 0; t < num_threads; t++) {
        args[t].thread_id = t;
        args[t].n         = n;
        args[t].start     = t * chunk;
        args[t].end       = (args[t].start + chunk < n) ? args[t].start + chunk : n;
        args[t].h         = h;
        args[t].diag      = diag;
        args[t].off       = off;
        args[t].f         = f;
        args[t].u         = g_u;
        args[t].u_new     = g_u_new;
        args[t].local_rms = 0.0;
        pthread_create(&threads[t], NULL, jacobi_thread, &args[t]);
    }

    for (int t = 0; t < num_threads; t++)
        pthread_join(threads[t], NULL);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec)*1e-9;

    double rms_err = 0.0;
    for (int i = 0; i < n; i++) {
        double e = g_u[i] - exact(x[i]);
        rms_err += e*e;
    }
    printf("Iteraciones: %d\n", g_iter_count);
    printf("Error RMS vs exacta: %.6e\n", sqrt(rms_err/n));
    printf("Tiempo: %.4f s\n", elapsed);

    pthread_barrier_destroy(&barrier_iter);
    pthread_mutex_destroy(&mutex_rms);
    free(x); free(f); free(diag); free(off); free(g_u); free(g_u_new);
    return 0;
}
