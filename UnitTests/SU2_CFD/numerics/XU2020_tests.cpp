#ifdef XU2020_STANDALONE
#define CATCH_CONFIG_MAIN
#endif
#include "catch.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/transition/xu2020_model.hpp"
#include <array>
#include <random>
#ifndef XU2020_STANDALONE
#include <sstream>
#include "../../../SU2_CFD/include/variables/CEulerVariable.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/transition/trans_convection.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/transition/trans_diffusion.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/transition/trans_sources.hpp"
#endif

TEST_CASE("XU2020 source Jacobian differentiates conservative scalars", "[XU2020]") {
  std::mt19937 random(2020);
  std::uniform_real_distribution<double> sample(0.0, 1.0);
  for (double a : {0.2, 0.88, 1.08, 1.4}) {
    for (int n = 0; n < 25; ++n) {
      const double rho = 0.4 + 1.6*sample(random), mu = 0.003;
      const double rt = a == 0.88 ? 2.0 : 1.0;
      const double ntscrit = 5+5*sample(random), g = 0.02+0.96*sample(random);
      const double strain = 0.1+8*sample(random), vort = 0.1+9*sample(random), d=0.3;
      std::array<double,3> w = {{rho*a*ntscrit, rho*3, rho*g}};
      const auto base = XU2020::IntermittencySource(w[0]/rho,w[2]/rho,rho,mu,rt*mu,strain,vort,d,ntscrit);
      const double expected[] = {base.dnts, 0.0, base.dgamma};
      for (int j=0; j<3; ++j) {
        const double h = 1.e-6*std::max(std::abs(w[j]),0.01);
        auto wp=w, wm=w; wp[j]+=h; wm[j]-=h;
        const auto qp = XU2020::IntermittencySource(wp[0]/rho,wp[2]/rho,rho,mu,rt*mu,strain,vort,d,ntscrit);
        const auto qm = XU2020::IntermittencySource(wm[0]/rho,wm[2]/rho,rho,mu,rt*mu,strain,vort,d,ntscrit);
        const double fd = (qp.q-qm.q)/(2*h);
        REQUIRE(std::abs(fd-expected[j]) < 2.e-7*std::max(1.0,std::abs(expected[j])));
      }
    }
  }
}

TEST_CASE("XU2020 source density cancellation and wall limit", "[XU2020]") {
  const auto a = XU2020::IntermittencySource(9.0,0.4,1.0,0.001,0.002,8.0,7.0,0.2,8.0);
  const auto b = XU2020::IntermittencySource(9.0,0.4,2.0,0.002,0.004,8.0,7.0,0.2,8.0);
  REQUIRE(b.q == Approx(2*a.q));
  REQUIRE(b.dnts == Approx(a.dnts));
  REQUIRE(b.dgamma == Approx(a.dgamma));
  const auto wall = XU2020::IntermittencySource(9.0,0.4,1.0,0.001,0.002,8.0,7.0,0.0,8.0);
  REQUIRE(wall.q == 0.0);
  REQUIRE(wall.dgamma == 0.0);
}

TEST_CASE("XU2020 variant B suppresses positive H only in Eq9", "[XU2020]") {
  auto evaluate = [](double helicity, double p=0.9) {
    return XU2020::ComputeGrowth<double>(1.,1.e-5,p,0.8,1000.,30.,0.01,
        helicity,0.,0.1,helicity,1.,1.,1.,1.,1.e-5,0.,1.,0.,true,1.4,0.72);
  };
  REQUIRE(evaluate(0.).cf == 0.0);
  const auto plus=evaluate(30.), minus=evaluate(-30.);
  REQUIRE(plus.status == 0);
  REQUIRE(minus.status == 0);
  REQUIRE(plus.onset > 0.0); // CF is eligible: the zero source must come from variant B.
  REQUIRE(plus.growth == 0.0);
  REQUIRE(plus.cf == 0.0);
  REQUIRE(minus.cf > 0.0);
  // H<0: variant B agrees with the previous | -0.75 H | speed ratio.
  const double ratio_a=0.75*30.*0.01/(0.8*minus.ue);
  const double growth_a=3.2*2.128*std::pow(ratio_a,1.07)*minus.hcf
      *(1+std::pow(std::abs(minus.hcf-0.35),1.5));
  REQUIRE(minus.growth == Approx(growth_a));
  REQUIRE(minus.cf == Approx(1000.*minus.onset*growth_a*minus.tcf));
  // Eq.(6) and every other indicator remain the same under a sign reversal.
  REQUIRE(plus.recf == Approx(minus.recf));
  REQUIRE(plus.recf0 == Approx(minus.recf0));
  REQUIRE(plus.onset == Approx(minus.onset));
  REQUIRE(plus.beta == Approx(minus.beta));
  REQUIRE(plus.hcf == Approx(minus.hcf));
  REQUIRE(plus.ts == Approx(minus.ts));
  REQUIRE(plus.ue*plus.ue == Approx(1.+7.*(1.-0.9/std::pow(0.9,1./1.4))));
  REQUIRE(evaluate(30.,-1.).status == 1);
}

TEST_CASE("XU2020 degenerate inputs and CF domain diagnostics are finite", "[XU2020]") {
  const auto wall=XU2020::ComputeGrowth<double>(1.,1.e-5,1.,0.,0.,0.,0.,0.,0.,0.,0.,
      1.,1.,1.,1.,1.e-5,0.,1.,0.,true,1.4,0.72);
  REQUIRE(wall.cf == 0.0);
  REQUIRE(wall.ts == 0.0);
  const auto g=XU2020::IntermittencySource(0.,1.e-8,1.,1.e-5,0.,0.,0.,0.1,9.);
  REQUIRE(std::isfinite(g.q));
  REQUIRE(std::isfinite(g.dgamma));
  const auto singular=XU2020::ComputeGrowth<double>(1.,1.e-5,1.,1.,1.,1.,0.1,1.,
      -0.1125*1.e-5/(std::pow(0.1/2.193,2)),0.1,1.,
      1.,1.,1.,1.,1.e-5,0.,1.,0.,true,1.4,0.72);
  REQUIRE(singular.status == 2);
  REQUIRE(std::isfinite(singular.cf));
}

#ifndef XU2020_STANDALONE
TEST_CASE("XU2020 actual flux classes carry all three conservative scalars", "[XU2020]") {
  std::stringstream options;
  options << "SOLVER=RANS\nKIND_TURB_MODEL=SST\nKIND_TRANS_MODEL=XU2020\n"
             "N_CRITICAL=10\nN_CRITICAL_CF=7\nREYNOLDS_NUMBER=1e5\nMGLEVEL=0\nTIME_DISCRE_TURB=EULER_IMPLICIT\n";
  CConfig config(options, SU2_COMPONENT::SU2_CFD, false);
  config.SetGlobalParam(MAIN_SOLVER::RANS, RUNTIME_TRANS_SYS);
  using Indices = CEulerVariable::CIndices<unsigned short>;
  for (unsigned short dim : {2,3}) {
    const Indices idx(dim,0);
    su2double vi[12]={}, vj[12]={}, normal[3]={1,0.2,-0.1};
    vi[idx.Density()]=1.2; vj[idx.Density()]=1.8;
    vi[idx.LaminarViscosity()]=vj[idx.LaminarViscosity()]=0.003;
    vi[idx.EddyViscosity()]=vj[idx.EddyViscosity()]=0.002;
    su2double qi[3]={8.8,3.0,0.4}, qj[3]={10.8,2.0,0.6};
    su2double xi[3]={}, xj[3]={1,0,0}, gradient[9]={};
    CUpwSca_TransXU2020<Indices> conv(dim,3,&config);
    CAvgGrad_TransXU2020<Indices> diff(dim,3,true,&config);
    conv.SetPrimitive(vi,vj); conv.SetNormal(normal); conv.SetScalarVar(qi,qj);
    diff.SetPrimitive(vi,vj); diff.SetNormal(normal); diff.SetScalarVar(qi,qj);
    diff.SetCoord(xi,xj);
    diff.SetScalarVarGradient(CMatrixView<const su2double>(gradient,dim),
                             CMatrixView<const su2double>(gradient,dim));
    auto check = [&](CNumerics& numerics) {
      const auto base=numerics.ComputeResidual(&config);
      su2double ji[3][3], jj[3][3];
      for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
        ji[r][c]=base.jacobian_i[r][c]; jj[r][c]=base.jacobian_j[r][c];
      }
      for (int side=0;side<2;++side) for (int c=0;c<3;++c) {
        auto* q=side==0?qi:qj;
        const auto rho=side==0?vi[idx.Density()]:vj[idx.Density()];
        const auto original=q[c];
        const su2double h=1.e-6;
        q[c]=original+h/rho;
        const auto plus=numerics.ComputeResidual(&config);
        su2double fp[3]; for (int r=0;r<3;++r) fp[r]=plus.residual[r];
        q[c]=original-h/rho;
        const auto minus=numerics.ComputeResidual(&config);
        for (int r=0;r<3;++r)
          REQUIRE((fp[r]-minus.residual[r])/(2*h)==Approx(side==0?ji[r][c]:jj[r][c]).margin(1.e-8));
        q[c]=original;
      }
    };
    for (su2double velocity : {-1.3,1.3}) {
      vi[idx.Velocity()]=vj[idx.Velocity()]=velocity;
      check(conv);
    }
    check(diff);

    CSourcePieceWise_TransXU2020<Indices> source(dim,3,&config);
    su2double vort[3]={0,0,7};
    source.SetPrimitive(vi,nullptr); source.SetTransVar(qi,nullptr);
    source.SetVolume(2.5); source.SetDistance(0.3,0);
    source.SetVorticity(vort,nullptr); source.SetStrainMag(8,0);
    source.SetXU2020Production(0.7,0.9);
    const auto actual=source.ComputeResidual(&config);
    const auto expected=XU2020::IntermittencySource<su2double>(
        qi[0],qi[2],vi[idx.Density()],0.003,0.002,8,7,0.3,10);
    REQUIRE(actual.residual[0]==Approx(0.7*2.5));
    REQUIRE(actual.residual[1]==Approx(0.9*2.5));
    REQUIRE(actual.residual[2]==Approx(expected.q*2.5));
    for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
      const auto value=r==2?(c==0?expected.dnts:(c==2?expected.dgamma:0)):0;
      REQUIRE(actual.jacobian_i[r][c]==Approx(value*2.5));
    }
  }
}
#endif
