/*
 * jacobi_poisson_1d_serial.c
 * Implementación serial del método de Jacobi para la Ecuación de Poisson 1D
 * Compilar: gcc -O2 -o jacobi_serial jacobi_poisson_1d_serial.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

/* Parámetros del problema */
#define A_BOUND   0.0
#define B_BOUND   1.0
#define UA        0.0
#define UB        0.0
#define TOL       1.0e-6
#define MAX_ITER  10000000

/* -------- Funciones del problema -------- */

double exact(double x) {
    return x * (x - 1.0) * exp(x);
}

double force(double x) {
    return -x * (x + 3.0) * exp(x);
}

/* -------- Construcción del sistema -------- */

/*
 * build_system: construye la malla, el vector f y la diagonal principal.
 * Se almacena la matriz tridiagonal de forma compacta con tres vectores:
 *   diag[i]  = 2/h^2  (diagonal principal, nodos interiores)
 *   off[i]   = -1/h^2 (subdiagonal y superdiagonal, misma por simetría)
 */
void build_system(int n, double h,
                  double *x, double *f,
                  double *diag, double *off) {
    /* Nodos de la malla */
    for (int i = 0; i < n; i++)
        x[i] = A_BOUND + i * h;

    /* Vector RHS con condiciones de frontera */
    f[0]     = UA;
    f[n - 1] = UB;
    for (int i = 1; i < n - 1; i++)
        f[i] = force(x[i]);

    /* Diagonal y off-diagonal */
    diag[0] = diag[n - 1] = 1.0;   /* ecuaciones de frontera */
    off[0]  = off[n - 1]  = 0.0;
    for (int i = 1; i < n - 1; i++) {
        diag[i] = 2.0 / (h * h);
        off[i]  = -1.0 / (h * h);
    }
}

/* -------- Iteración de Jacobi -------- */

/*
 * jacobi_serial: ejecuta la iteración de Jacobi hasta convergencia.
 * Devuelve el número de iteraciones realizadas.
 *
 * Nota: se usan dos buffers (ping-pong) para evitar leer valores
 * ya actualizados dentro de la misma iteración — requisito fundamental
 * del método de Jacobi (a diferencia de Gauss-Seidel).
 */
int jacobi_serial(int n, double h,
                  double *diag, double *off,
                  double *f, double *u) {
    /* Buffers ping-pong */
    double *u_new = (double *)malloc(n * sizeof(double));
    if (!u_new) { perror("malloc"); exit(EXIT_FAILURE); }

    int iter = 0;
    double rms_res;

    /* Inicialización: u = 0 (guess inicial) */
    memset(u, 0, n * sizeof(double));
    u[0]     = UA;
    u[n - 1] = UB;

    do {
        /* --- Actualización Jacobi --- */
        /* Nodos de frontera: valores fijos */
        u_new[0]     = UA;
        u_new[n - 1] = UB;

        /* Nodos interiores: u_new[i] = (f[i] - off*(u[i-1]+u[i+1])) / diag[i]
         * Para el sistema tridiagonal -1/h²·u_{i-1} + 2/h²·u_i - 1/h²·u_{i+1} = f_i
         * => u_new[i] = (f[i] + (1/h²)*(u[i-1]+u[i+1])) / (2/h²)
         *             = (h²·f[i] + u[i-1] + u[i+1]) / 2
         */
        for (int i = 1; i < n - 1; i++) {
            u_new[i] = (f[i] - off[i] * (u[i - 1] + u[i + 1])) / diag[i];
        }

        /* --- Cálculo del residual RMS --- */
        rms_res = 0.0;
        /* Frontera: residual = u - f (condición de Dirichlet exacta) */
        double r0 = u_new[0] - f[0];
        double rn = u_new[n-1] - f[n-1];
        rms_res += r0*r0 + rn*rn;

        for (int i = 1; i < n - 1; i++) {
            /* r_i = diag*u[i] + off*(u[i-1]+u[i+1]) - f[i] */
            double r = diag[i] * u_new[i]
                     + off[i]  * (u_new[i - 1] + u_new[i + 1])
                     - f[i];
            rms_res += r * r;
        }
        rms_res = sqrt(rms_res / n);

        /* --- Swap de buffers --- */
        double *tmp = u_new;
        u_new = u;
        u     = tmp;  /* al final del loop, u apunta al resultado más reciente */

        iter++;

    } while (rms_res > TOL && iter < MAX_ITER);

    /* Asegurar que el resultado quede en el puntero original */
    if (u_new != u)
        memcpy(u_new, u, n * sizeof(double));

    free(u_new);
    return iter;
}

/* -------- Main -------- */

int main(int argc, char *argv[]) {
    int k = (argc > 1) ? atoi(argv[1]) : 5;   /* índice de malla, default k=5 */
    int n = (1 << k) + 1;                      /* n = 2^k + 1 */
    double h = (B_BOUND - A_BOUND) / (n - 1);

    printf("=== Jacobi Poisson 1D — Serial ===\n");
    printf("k=%d  n=%d  h=%.6f  tol=%.1e\n\n", k, n, h, TOL);

    /* Reserva de memoria */
    double *x    = (double *)malloc(n * sizeof(double));
    double *f    = (double *)malloc(n * sizeof(double));
    double *diag = (double *)malloc(n * sizeof(double));
    double *off  = (double *)malloc(n * sizeof(double));
    double *u    = (double *)calloc(n,   sizeof(double));

    build_system(n, h, x, f, diag, off);

    /* Medición de tiempo */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int iters = jacobi_serial(n, h, diag, off, f, u);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    /* Error RMS vs solución exacta */
    double rms_err = 0.0;
    for (int i = 0; i < n; i++) {
        double e = u[i] - exact(x[i]);
        rms_err += e * e;
    }
    rms_err = sqrt(rms_err / n);

    printf("Iteraciones: %d\n", iters);
    printf("Error RMS vs exacta: %.6e\n", rms_err);
    printf("Tiempo: %.4f s\n", elapsed);

    /* Muestra primeros/últimos nodos */
    printf("\n%4s %10s %12s %12s\n", "i", "x", "u_exact", "u_jacobi");
    for (int i = 0; i < (n < 10 ? n : 5); i++)
        printf("%4d %10.4f %12.6f %12.6f\n", i+1, x[i], exact(x[i]), u[i]);
    if (n >= 10) {
        printf("  ...\n");
        for (int i = n-3; i < n; i++)
            printf("%4d %10.4f %12.6f %12.6f\n", i+1, x[i], exact(x[i]), u[i]);
    }

    free(x); free(f); free(diag); free(off); free(u);
    return 0;
}
