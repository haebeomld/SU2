/* Xu et al. (2020), CJA 33:3073-3081, doi:10.1016/j.cja.2020.05.012. */
#pragma once
#include "CTurbVariable.hpp"
#include "../numerics/turbulent/transition/xu2020_model.hpp"

class CTransXU2020Variable final : public CTurbVariable {
  VectorType gamma_eff, production_ts, production_cf;
  MatrixType diagnostics;
 public:
  CTransXU2020Variable(su2double nts, su2double ncf, su2double gamma, unsigned long npoint,
                      unsigned long ndim, unsigned long nvar, CConfig* config);
  su2double GetIntermittencyEff(unsigned long p) const override { return gamma_eff(p); }
  void SetIntermittencyEff(unsigned long p, su2double value) override { gamma_eff(p) = value; }
  void SetProduction(unsigned long p, su2double ts, su2double cf) {
    production_ts(p) = ts; production_cf(p) = cf;
  }
  su2double GetProductionTS(unsigned long p) const { return production_ts(p); }
  su2double GetProductionCF(unsigned long p) const { return production_cf(p); }
  void SetGrowth(unsigned long p, const XU2020::Growth<su2double>& r) {
    SetProduction(p, r.ts, r.cf);
    const su2double values[] = {r.ue, r.beta, r.hcf, r.recf, r.recf0,
                               r.onset, r.growth, r.tcf, su2double(r.status)};
    for (unsigned short j = 0; j < 9; ++j) diagnostics(p, j) = values[j];
  }
  su2double GetDiagnostic(unsigned long p, unsigned short j) const { return diagnostics(p, j); }
};
