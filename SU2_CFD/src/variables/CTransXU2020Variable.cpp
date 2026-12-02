#include "../../include/variables/CTransXU2020Variable.hpp"

CTransXU2020Variable::CTransXU2020Variable(su2double nts, su2double ncf, su2double gamma,
    unsigned long npoint, unsigned long ndim, unsigned long nvar, CConfig* config)
    : CTurbVariable(npoint, ndim, nvar, config) {
  // Solution stores primitive scalars; the conservative linear increments are rho*Solution.
  for (unsigned long p = 0; p < nPoint; ++p) {
    Solution(p, 0) = nts; Solution(p, 1) = ncf; Solution(p, 2) = gamma;
  }
  Solution_Old = Solution;
  gamma_eff.resize(nPoint) = gamma;
  production_ts.resize(nPoint) = 0.0;
  production_cf.resize(nPoint) = 0.0;
  diagnostics.resize(nPoint, 9) = su2double(0.0);
}
