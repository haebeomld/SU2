/*!
 * \brief Algebraic kernels for Xu et al. (2020), CJA 33:3073-3081.
 * DOI: 10.1016/j.cja.2020.05.012. Equation numbers below refer to that paper.
 * No solver/config dependency: the same kernels are exercised by standalone tests.
 */
#pragma once
#include <cmath>

namespace XU2020 {
constexpr double GammaFloor = 1.e-8;

template <class S> struct Growth {
  S ts = 0, cf = 0, ue = 0, beta = 0, hcf = 0, recf = 0, recf0 = 0;
  S onset = 0, growth = 0, tcf = 1;
  // 0: valid; 1: invalid thermodynamics; 2: singular beta; 3: CF correlation outside domain.
  unsigned short status = 0;
};

/*! \brief Ref.33 (Coder 2014) TS source for Eq.(1), with primitive inputs. */
template <class S> S TSProduction(S rho, S mu, S speed, S strain, S vort, S d, S ue) {
  using std::exp; using std::pow; using std::tanh;
  if (d <= 0 || ue <= 0 || mu <= 0) return S(0);
  const S raw_hl = strain*d/ue;
  const S hl = raw_hl < 0.328 ? S(0.328) : raw_hl;
  const S h = (((13.9766*hl - 22.9166)*hl + 13.7227)*hl - 1.0023)*hl + 1.6778;
  const S D = (0.0616*h*h + 0.2339*h + 3.4298)
            / (0.0047*h*h*h - 0.1056*h*h + 0.9350*h - 1.2071);
  const S l = (6.54*h - 14.07)/(h*h);
  // (1+m)*l, avoiding a removable division by l.
  const S growth = 0.5*D*(l + 0.058*(h-4)*(h-4)/(h-1) - 0.068);
  const S ky = -0.00315*h*h*h + 0.0986*h*h - 0.242*h + 3.739;
  const S ret0 = pow(S(10), S(0.7*tanh(S(14/(h-1)-9.24))
                              + 2.492/pow(S(h-1), 0.43) + 0.62));
  if (rho*speed*d/mu < ky*ret0) return S(0);
  const S dn = 0.028*(h-1) - 0.0345*exp(S(-pow(S(3.87/(h-1)-2.52), 2.0)));
  const S source = rho*vort*growth*dn;
  return source > 0 ? source : S(0);
}

/*! \brief Eqs.(3)-(18). Evaluation of max-derived indicators is supplied by the caller.
 * max_d2s: Eq.(14) indicator; helicity_for_re: U dot curl(U) indicator for Eq.(6).
 * The caller must document whether these are profile maxima or pointwise surrogates.
 * Viscosity at Te is evaluated using the configured constant/Sutherland law.
 */
template <class S> Growth<S> ComputeGrowth(
    S rho, S mu, S pressure, S speed, S strain, S vort, S distance,
    S helicity, S stream_pressure_grad, S max_d2s, S helicity_for_re,
    S pinf, S rhoinf, S uinf2, S tinf, S muconst,
    S muref, S tref, S sutherland, bool constant_mu, S gammah, S pr) {
  using std::exp; using std::fabs; using std::pow; using std::sqrt; using std::tanh;
  Growth<S> r;
  if (rho <= 0 || mu <= 0 || pressure <= 0 || pinf <= 0 || rhoinf <= 0) {
    r.status = 1; return r;
  }
  if (speed <= 1.e-15 || distance <= 1.e-10) return r;
  const S ratio = pressure/pinf;
  const S rhoe = rhoinf*pow(ratio, S(1/gammah)); // unnumbered relation following (12).
  const S ue2 = uinf2 + 2*gammah/(gammah-1)*(pinf/rhoinf-pressure/rhoe); // (11).
  if (ue2 < -1.e-10*(1+uinf2)) { r.status = 1; return r; }
  if (ue2 <= 1.e-20) return r;
  r.ue = sqrt(ue2);
  const S ae2 = gammah*pressure/rhoe; // (12), equivalent ideal-gas form.
  const S tw_te = 1 + 0.5*(gammah-1)*sqrt(pr)*ue2/ae2; // (10).
  r.tcf = pow(S(1/tw_te), 0.4); // unnumbered compressibility factor.
  const S te = tinf*ratio*rhoinf/rhoe;
  const S mue = constant_mu ? muconst
      : S(muref*pow(S(te/tref), 1.5)*(tref+sutherland)/(te+sutherland));
  const S nue = mue/rhoe;
  r.ts = TSProduction(rho, mu, speed, strain, vort, distance, r.ue);
  if (strain <= 0 || fabs(helicity) <= 1.e-30) return r;

  // (16)-(18) contracted with the local velocity direction, giving (15).
  const S dueds = -stream_pressure_grad/(rhoe*r.ue);
  const S theta = max_d2s/(2.193*r.ue); // (14).
  const S lambda = rho*theta*theta/mu*dueds;
  const S denom = 0.45 - 4*lambda;
  if (fabs(denom) < 1.e-10) { r.status = 2; return r; }
  r.beta = 2*lambda/denom; // (13).
  // Avoid exponent overflow outside the correlation domain; status is output, never hidden.
  if (r.beta < -10 || r.beta > 10) { r.status = 3; return r; }
  r.hcf = 0.01331*exp(S(-6.851*r.beta)) + 0.3347*exp(S(-0.06444*r.beta)); // (8).
  const S b2 = r.beta*r.beta;
  const S ratio_denom = 71.81*b2 + 158.7*r.beta + 38.86;
  if (fabs(ratio_denom) < 1.e-12) { r.status = 3; return r; }
  const S re_ratio = (50.48*b2 + 146.7*r.beta + 39.52)/ratio_denom; // (6).
  if (re_ratio <= 0) { r.status = 3; return r; }
  // Keep the previous Eq.(6) magnitude treatment; only Eq.(9) uses variant B below.
  const S reh = distance*distance*fabs(helicity_for_re)/(nue*r.ue);
  r.recf = reh/re_ratio;
  const S h_crossflow_new = helicity*distance/(speed*r.ue);
  const S h_crossflow_limited = h_crossflow_new < 0 ? h_crossflow_new : S(0);
  const S wratio = -0.75*h_crossflow_limited; // Variant B: H*=min(H,0), Eq.(9).
  r.recf0 = (0.4329*pow(r.hcf, -3.436)+38.96)*tw_te; // (5).
  if (r.recf0 >= 336) { r.status = 3; return r; }
  if (r.recf >= r.recf0)
    r.onset = pow(S(tanh(S((r.recf-r.recf0)/(336-r.recf0)))), 0.4); // (4).
  r.growth = 3.2*2.128*pow(wratio, 1.07)*r.hcf
             *(1+pow(S(fabs(S(r.hcf-0.35))), 1.5)); // (7), Cs=3.2.
  r.cf = rho*strain*r.onset*r.growth*r.tcf; // (3).
  return r;
}

template <class S> struct GammaSource { S q = 0, dnts = 0, dgamma = 0; };

/*! \brief Eq.(21) source from Ref.32 (Coder2013), derivatives w.r.t. rho*N_TS, rho*gamma. */
template <class S> GammaSource<S> IntermittencySource(
    S nts, S gamma, S rho, S mu, S mut, S strain, S vort, S d, S ncrit) {
  using std::exp; using std::pow; using std::sqrt; using std::tanh;
  GammaSource<S> r;
  if (d <= 1.e-10 || rho <= 0 || mu <= 0 || ncrit <= 0) return r;
  const S g = gamma < GammaFloor ? S(GammaFloor) : gamma;
  const S a = nts/ncrit;
  const S a4 = a*a*a*a;
  const S rt = mut/mu;
  const S raw_b = 1-pow(S(rt/2.5), 3.0);
  const S b = raw_b > 0 ? raw_b : S(0);
  const S aa = a > a4 ? a : a4;
  const S capped = aa < 2 ? aa : S(2);
  const S f = capped > b ? S(capped-b) : S(0);
  S df = 0;
  if (f > 0) {
    if (a < 1) df = 1/ncrit;
    else if (a4 < 2) df = 4*a*a*a/ncrit;
  }
  S fturb = 0;
  if (strain > 0) {
    const S t = 16*(mu/rho)/(0.41*0.41*d*d*strain);
    fturb = exp(S(-pow(S(rt/4), 4.0)))*(1-tanh(S(t*t*t)));
  }
  const S pg = 0.64*rho*strain*sqrt(S(g*f))*(1-g);
  const S eg = 0.06*rho*vort*g*fturb*(50*g-1);
  r.q = pg-eg;
  if (f > 0) r.dnts = 0.64*strain*sqrt(g)*(1-g)/(2*sqrt(f))*df;
  if (gamma >= GammaFloor)
    r.dgamma = 0.64*strain*sqrt(f)*(0.5/sqrt(g)-1.5*sqrt(g))
               -0.06*vort*fturb*(100*g-1);
  return r;
}
}  // namespace XU2020
