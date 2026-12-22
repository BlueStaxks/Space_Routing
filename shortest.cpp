#include "shortest.h"

namespace titan {

RouteLimits::RouteLimits(const World& w, const TitanParams& tp)
    : push(tp.pushKms * 1e-3), middle(tp.middleKms * 1e-3), brake(tp.brakeKms * 1e-3), passAlt(tp.passMinKm * 1e-3),
      from(fmax(3600.0, w.timeOf(tp.windowFromJd))), to(w.timeOf(tp.windowToJd)),
      latest((w.eph.numFrames - 1) * w.eph.dt - 12 * 86400.0) {}   // room for the 10 orbits of the check (10.8 days at 10000 km)

// min g'w + 1/2 w'Mw with G w <= b (m rows, few): see shortest.h.
bool smallQP(int n, const std::vector<double>& M, const std::vector<double>& g, int m, const std::vector<double>& G,
             const std::vector<double>& b, std::vector<double>& w, std::vector<double>& mult) {
    std::vector<double> A = M;                             // Cholesky: positive definite?
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < i; k++) A[i * n + i] -= A[i * n + k] * A[i * n + k];
        if (!(A[i * n + i] > 0)) return false;
        A[i * n + i] = sqrt(A[i * n + i]);
        for (int r = i + 1; r < n; r++) {
            for (int k = 0; k < i; k++) A[r * n + i] -= A[r * n + k] * A[i * n + k];
            A[r * n + i] /= A[i * n + i];
        }
    }
    for (int set = 0; set < (1 << m); set++) {             // bit i: limit i holds the step
        std::vector<int> act;
        for (int i = 0; i < m; i++) if (set >> i & 1) act.push_back(i);
        const int k = (int)act.size(), N = n + k;
        if (k > n) continue;
        std::vector<double> K(N * N, 0), r(N), x;
        for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) K[i * N + j] = M[i * n + j]; r[i] = -g[i]; }
        for (int a = 0; a < k; a++) {
            for (int j = 0; j < n; j++) K[(n + a) * N + j] = K[j * N + n + a] = G[act[a] * n + j];
            r[n + a] = b[act[a]];
        }
        if (!solveLinear(K, r, N, x)) continue;
        bool fits = true;
        for (int a = 0; a < k && fits; a++) fits = x[n + a] >= 0;
        for (int i = 0; i < m && fits; i++) if (!(set >> i & 1)) {
            double s = 0; for (int j = 0; j < n; j++) s += G[i * n + j] * x[j];
            fits = s <= b[i] + 1e-9 * (1 + fabs(b[i]));
        }
        if (!fits) continue;                               // M positive definite: the first that fits is the only one
        w.assign(x.begin(), x.begin() + n); mult.assign(m, 0);
        for (int a = 0; a < k; a++) mult[act[a]] = x[n + a];
        return true;
    }
    return false;
}

}  // namespace titan
