#pragma once
// Small dense solves for the full-physics solvers (n up to some tens).
#include <cmath>
#include <utility>
#include <vector>

// Gaussian elimination with partial pivoting: A x = b, A row by row. False if A is singular.
inline bool solveLinear(std::vector<double> A, std::vector<double> b, int n, std::vector<double>& x) {
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++) if (fabs(A[r * n + c]) > fabs(A[p * n + c])) p = r;
        if (fabs(A[p * n + c]) < 1e-300) return false;
        if (p != c) { for (int k = 0; k < n; k++) std::swap(A[c * n + k], A[p * n + k]); std::swap(b[c], b[p]); }
        for (int r = c + 1; r < n; r++) {
            double f = A[r * n + c] / A[c * n + c];
            for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    x.assign(n, 0);
    for (int r = n - 1; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < n; k++) s -= A[r * n + k] * x[k];
        x[r] = s / A[r * n + r];
    }
    return true;
}

// Fewer conditions than unknowns: the step dx that removes the residual r (nr values) with the least
// weighted change, dx = W J^T z with (J W J^T) z = -r. J is nr x nx, row by row.
//   weigh(a, j)  a times the weight of unknown j
//   damp(A)      changes the nr x nr matrix J W J^T before the solve (Levenberg damping)
// g receives J^T z; the caller multiplies by its weights.
template <class Weigh, class Damp>
bool leastChange(const double* J, int nr, int nx, const double* r, Weigh weigh, Damp damp, double* g) {
    std::vector<double> A(nr * nr, 0), b(nr), z;
    for (int i = 0; i < nr; i++)
        for (int k = 0; k < nr; k++)
            for (int j = 0; j < nx; j++) A[i * nr + k] += weigh(J[i * nx + j] * J[k * nx + j], j);
    damp(A);
    for (int i = 0; i < nr; i++) b[i] = -r[i];
    if (!solveLinear(A, b, nr, z)) return false;
    for (int j = 0; j < nx; j++) {
        g[j] = 0;
        for (int i = 0; i < nr; i++) g[j] += J[i * nx + j] * z[i];
    }
    return true;
}

inline double rms(const double* r, int n) { double s = 0; for (int i = 0; i < n; i++) s += r[i] * r[i]; return sqrt(s / n); }
