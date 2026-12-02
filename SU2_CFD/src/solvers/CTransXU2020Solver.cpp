/*!
 * \file CTransXU2020Solver.cpp
 * \brief Three-scalar Xu2020 SST-AFT transition model solver.
 * \author S. Kang.
 * \version 8.1.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2024, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "../../include/solvers/CTransXU2020Solver.hpp"
#include "../../include/variables/CTransXU2020Variable.hpp"
#include "../../include/variables/CFlowVariable.hpp"
#include "../../include/numerics/turbulent/transition/xu2020_model.hpp"
#include "../../../Common/include/parallelization/omp_structure.hpp"
#include "../../../Common/include/toolboxes/geometry_toolbox.hpp"

/* Xu2020 Eqs.(1),(2),(21): primitive storage (N_TS,N_CF,gamma), conservative increments.
 * Fully local first implementation: max-derived CF correlations are evaluated pointwise.
 * See Docs/XU2020.md for the explicit approximation and correlation-domain diagnostics.
 */
CTransXU2020Solver::CTransXU2020Solver(CGeometry *geometry, CConfig *config, unsigned short iMesh)
    : CTurbSolver(geometry, config, true) {
  if (config->GetnMGLevels() != 0 || config->GetMultizone_Problem() || config->GetDynamic_Grid() ||
      config->GetAxisymmetric() || config->GetWall_Functions() || config->GetInlet_Profile_From_File() ||
      config->GetKind_Species_Model() != SPECIES_MODEL::NONE) {
    SU2_MPI::Error("XU2020 currently requires MGLEVEL=0, a static single zone, no wall functions, "
                   "no inlet profile files, no species, and no axisymmetric formulation.", CURRENT_FUNCTION);
  }
  for (unsigned short marker = 0; marker < nMarker; ++marker) {
    const auto kind = config->GetMarker_All_KindBC(marker);
    if (kind == ISOTHERMAL ||
        (kind == HEAT_FLUX && config->GetWall_HeatFlux(config->GetMarker_All_TagBound(marker)) != 0.0))
      SU2_MPI::Error("XU2020 Eq.(10) currently assumes an adiabatic wall: use MARKER_HEATFLUX with zero flux.",
                     CURRENT_FUNCTION);
  }
  unsigned long iPoint;

  bool multizone = config->GetMultizone_Problem();

  /*--- Dimension of the problem --> 3 Transport equations (N_TS, N_CF, gamma) ---*/
  nVar = 3;
  nPrimVar = 3;
  nPoint = geometry->GetnPoint();
  nPointDomain = geometry->GetnPointDomain();

  /*--- Initialize nVarGrad for deallocation ---*/

  nVarGrad = nVar;

  /*--- Define geometry constants in the solver structure ---*/

  nDim = geometry->GetnDim();

  /*--- Define variables needed for transition from config file */


  /*--- Single grid simulation ---*/

  if (iMesh == MESH_0) {

    /*--- Define some auxiliary vector related with the residual ---*/

    Residual_RMS.resize(nVar,0.0);
    Residual_Max.resize(nVar,0.0);
    Point_Max.resize(nVar,0);
    Point_Max_Coord.resize(nVar,nDim) = su2double(0.0);

    /*--- Initialization of the structure of the whole Jacobian ---*/

    if (rank == MASTER_NODE) cout << "Initialize Jacobian structure (XU2020 transition model)." << endl;
    Jacobian.Initialize(nPoint, nPointDomain, nVar, nVar, true, geometry, config, ReducerStrategy);
    LinSysSol.Initialize(nPoint, nPointDomain, nVar, 0.0);
    LinSysRes.Initialize(nPoint, nPointDomain, nVar, 0.0);
    System.SetxIsZero(true);

    if (ReducerStrategy)
      EdgeFluxes.Initialize(geometry->GetnEdge(), geometry->GetnEdge(), nVar, nullptr);

    /*--- Initialize the BGS residuals in multizone problems. ---*/
    if (multizone){
      Residual_BGS.resize(nVar,0.0);
      Residual_Max_BGS.resize(nVar,0.0);
      Point_Max_BGS.resize(nVar,0);
      Point_Max_Coord_BGS.resize(nVar,nDim) = su2double(0.0);
    }

  }

  /*--- Initialize lower and upper limits---*/
  lowerlimit[0] = lowerlimit[1] = 0.0;
  upperlimit[0] = upperlimit[1] = 20.0;
  lowerlimit[2] = XU2020::GammaFloor;
  upperlimit[2] = 1.0;
  Solution_Inf[0] = Solution_Inf[1] = 0.0;
  Solution_Inf[2] = config->GetIntermittency_FreeStream();
  nodes = new CTransXU2020Variable(Solution_Inf[0], Solution_Inf[1], Solution_Inf[2],
                                  nPoint, nDim, nVar, config);
  SetBaseClassPointerToNodes();

  /*--- MPI solution ---*/

  InitiateComms(geometry, config, MPI_QUANTITIES::SOLUTION);
  CompleteComms(geometry, config, MPI_QUANTITIES::SOLUTION);

  /*--- Initializate quantities for SlidingMesh Interface ---*/

  SlidingState.resize(nMarker);
  SlidingStateNodes.resize(nMarker);

  for (unsigned long iMarker = 0; iMarker < nMarker; iMarker++) {
    if (config->GetMarker_All_KindBC(iMarker) == FLUID_INTERFACE) {
      SlidingState[iMarker].resize(nVertex[iMarker], nPrimVar+1) = nullptr;
      SlidingStateNodes[iMarker].resize(nVertex[iMarker],0);
    }
  }

  /*-- Allocation of inlets has to happen in derived classes (not CTurbSolver),
    due to arbitrary number of turbulence variables ---*/

  Inlet_TurbVars.resize(nMarker);
  for (unsigned long iMarker = 0; iMarker < nMarker; iMarker++) {
    Inlet_TurbVars[iMarker].resize(nVertex[iMarker],nVar);
    for (unsigned long iVertex = 0; iVertex < nVertex[iMarker]; ++iVertex) {
      for (unsigned short iVar = 0; iVar < nVar; ++iVar)
        Inlet_TurbVars[iMarker](iVertex,iVar) = Solution_Inf[iVar];
    }
  }

   const su2double CFL = config->GetCFL(MGLevel)*config->GetCFLRedCoeff_Turb();
  for (iPoint = 0; iPoint < nPoint; iPoint++) {
    nodes->SetLocalCFL(iPoint, CFL);

  }
  Min_CFL_Local = CFL;
  Max_CFL_Local = CFL;
  Avg_CFL_Local = CFL;

  /*--- Add the solver name. ---*/
  SolverName = "XU2020 transition";

}

void CTransXU2020Solver::Preprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config,
    unsigned short iMesh, unsigned short iRKStep, unsigned short RunTime_EqSystem, bool Output) {
  SU2_OMP_SAFE_GLOBAL_ACCESS(config->SetGlobalParam(config->GetKind_Solver(), RunTime_EqSystem);)
  CommonPreprocessing(geometry, config, Output);
  auto* flow = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());
  auto* xu = su2staticcast_p<CTransXU2020Variable*>(nodes);
  const auto vinf = config->GetVelocity_FreeStreamND();
  su2double uinf2 = 0.0;
  for (unsigned short j = 0; j < nDim; ++j) uinf2 += vinf[j]*vinf[j];
  const bool constant = config->GetKind_ViscosityModel() == VISCOSITYMODEL::CONSTANT;
  const su2double muref = constant ? 0.0 : config->GetMu_RefND();
  const su2double tref = constant ? 1.0 : config->GetMu_Temperature_RefND();
  const su2double ss = constant ? 0.0 : config->GetMu_SND();
  AD::StartNoSharedReading();
  SU2_OMP_FOR_STAT(omp_chunk_size)
  for (unsigned long p = 0; p < nPoint; ++p) {
    su2double speed2 = 0, helicity = 0, udotp = 0;
    const auto vort = flow->GetVorticity(p);
    for (unsigned short j = 0; j < nDim; ++j) {
      const su2double v = flow->GetVelocity(p, j);
      speed2 += v*v;
      helicity += v*vort[j];
      udotp += v*flow->GetGradient_Primitive(p, prim_idx.Pressure(), j);
    }
    const su2double speed = sqrt(speed2);
    const su2double d = geometry->nodes->GetWall_Distance(p);
    const su2double strain = flow->GetStrainMag(p);
    const su2double stream_dp = speed > 1.e-15 ? su2double(udotp/speed) : su2double(0);
    // Explicit pointwise surrogate for Eq.(14)'s max(y^2 S) and Eq.(6)'s envelope calibration.
    const auto growth = XU2020::ComputeGrowth<su2double>(
        flow->GetDensity(p), flow->GetLaminarViscosity(p), flow->GetPressure(p),
        speed, strain, GeometryToolbox::Norm(3, vort), d, helicity, stream_dp,
        d*d*strain, helicity,
        config->GetPressure_FreeStreamND(), config->GetDensity_FreeStreamND(), uinf2,
        config->GetTemperature_FreeStreamND(), config->GetMu_ConstantND(),
        muref, tref, ss, constant, config->GetGamma(), config->GetPrandtl_Lam());
    if (growth.status == 1)
      SU2_MPI::Error("XU2020 encountered invalid pressure/density or negative edge-speed squared.", CURRENT_FUNCTION);
    xu->SetGrowth(p, growth);
  }
  END_SU2_OMP_FOR
  AD::EndNoSharedReading();
}

void CTransXU2020Solver::Postprocessing(CGeometry* geometry, CSolver** solver_container,
                                      CConfig* config, unsigned short iMesh) {
  AD::StartNoSharedReading();
  SU2_OMP_FOR_STAT(omp_chunk_size)
  for (unsigned long p = 0; p < nPoint; ++p) {
    const su2double delta = max(nodes->GetSolution(p,0)-config->GetN_Critical(),
                                nodes->GetSolution(p,1)-config->GetN_Critical_CF());
    // Eq.(19): do not cap gamma_eff at 1; only k destruction is capped in Eq.(20).
    nodes->SetIntermittencyEff(p, max(nodes->GetSolution(p,2), exp(2.0*delta)));
  }
  END_SU2_OMP_FOR
  AD::EndNoSharedReading();
}

void CTransXU2020Solver::Viscous_Residual(const unsigned long iEdge, const CGeometry* geometry, CSolver** solver_container,
                                     CNumerics* numerics, const CConfig* config) {

  /*--- Define an object to set solver specific numerics contribution. ---*/

  auto SolverSpecificNumerics = [&](unsigned long iPoint, unsigned long jPoint) {};

  /*--- Now instantiate the generic implementation with the functor above. ---*/

  Viscous_Residual_impl(SolverSpecificNumerics, iEdge, geometry, solver_container, numerics, config);
}


void CTransXU2020Solver::Source_Residual(CGeometry* geometry, CSolver** solver_container,
    CNumerics** numerics_container, CConfig* config, unsigned short iMesh) {
  const bool implicit = config->GetKind_TimeIntScheme() == EULER_IMPLICIT;
  auto* flow = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());
  auto* xu = su2staticcast_p<CTransXU2020Variable*>(nodes);
  auto* numerics = numerics_container[SOURCE_FIRST_TERM + omp_get_thread_num()*MAX_TERMS];
  AD::StartNoSharedReading();
  SU2_OMP_FOR_DYN(omp_chunk_size)
  for (unsigned long p = 0; p < nPointDomain; ++p) {
    numerics->SetPrimitive(flow->GetPrimitive(p), nullptr);
    numerics->SetTransVar(nodes->GetSolution(p), nullptr);
    numerics->SetVolume(geometry->nodes->GetVolume(p));
    numerics->SetDistance(geometry->nodes->GetWall_Distance(p), 0.0);
    numerics->SetVorticity(flow->GetVorticity(p), nullptr);
    numerics->SetStrainMag(flow->GetStrainMag(p), 0.0);
    numerics->SetXU2020Production(xu->GetProductionTS(p), xu->GetProductionCF(p));
    auto residual = numerics->ComputeResidual(config);
    LinSysRes.SubtractBlock(p, residual);
    if (implicit) Jacobian.SubtractBlock2Diag(p, residual.jacobian_i);
  }
  END_SU2_OMP_FOR
  AD::EndNoSharedReading();
}

void CTransXU2020Solver::Source_Template(CGeometry *geometry, CSolver **solver_container, CNumerics *numerics,
                                       CConfig *config, unsigned short iMesh) {
}

void CTransXU2020Solver::BC_HeatFlux_Wall(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                                      CNumerics *visc_numerics, CConfig *config, unsigned short val_marker) {

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);

  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {

    const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();

    /*--- Check if the node belongs to the domain (i.e, not a halo node) ---*/

    if (geometry->nodes->GetDomain(iPoint)) {

      /*--- Allocate the value at the infinity ---*/

      auto V_infty = solver_container[FLOW_SOL]->GetCharacPrimVar(val_marker, iVertex);

      /*--- Retrieve solution at the farfield boundary node ---*/

      auto V_domain = solver_container[FLOW_SOL]->GetNodes()->GetPrimitive(iPoint);

      conv_numerics->SetPrimitive(V_domain, V_infty);

      /*--- Set turbulent variable at the wall, and at infinity ---*/

      conv_numerics->SetScalarVar(nodes->GetSolution(iPoint), Solution_Inf);

      /*--- Set Normal (it is necessary to change the sign) ---*/
      /*--- It's mean wall normal zero flux. */

      su2double Normal[MAXNDIM] = {0.0};
      for (auto iDim = 0u; iDim < nDim; iDim++)
        Normal[iDim] = -geometry->vertex[val_marker][iVertex]->GetNormal(iDim);
      conv_numerics->SetNormal(Normal);

      /*--- Grid Movement ---*/

      if (dynamic_grid)
        conv_numerics->SetGridVel(geometry->nodes->GetGridVel(iPoint),
                                  geometry->nodes->GetGridVel(iPoint));

      /*--- Compute residuals and Jacobians ---*/

      auto residual = conv_numerics->ComputeResidual(config);

      /*--- Add residuals and Jacobians ---*/

      LinSysRes.AddBlock(iPoint, residual);
      if (implicit) Jacobian.AddBlock2Diag(iPoint, residual.jacobian_i);
    }
  }
  END_SU2_OMP_FOR

}

void CTransXU2020Solver::BC_Isothermal_Wall(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                                        CNumerics *visc_numerics, CConfig *config, unsigned short val_marker) {

  BC_HeatFlux_Wall(geometry, solver_container, conv_numerics, visc_numerics, config, val_marker);

}

void CTransXU2020Solver::BC_Inlet(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics, CNumerics *visc_numerics, CConfig *config,
                                unsigned short val_marker) {
  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);

  /*--- Loop over all the vertices on this boundary marker ---*/

  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {

    const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();

    /*--- Check if the node belongs to the domain (i.e., not a halo node) ---*/

    if (geometry->nodes->GetDomain(iPoint)) {

      /*--- Normal vector for this vertex (negate for outward convention) ---*/

      su2double Normal[MAXNDIM] = {0.0};
      for (auto iDim = 0u; iDim < nDim; iDim++)
        Normal[iDim] = -geometry->vertex[val_marker][iVertex]->GetNormal(iDim);
      conv_numerics->SetNormal(Normal);

      /*--- Allocate the value at the inlet ---*/

      auto V_inlet = solver_container[FLOW_SOL]->GetCharacPrimVar(val_marker, iVertex);

      /*--- Retrieve solution at the farfield boundary node ---*/

      auto V_domain = solver_container[FLOW_SOL]->GetNodes()->GetPrimitive(iPoint);

      /*--- Set various quantities in the solver class ---*/

      conv_numerics->SetPrimitive(V_domain, V_inlet);

      // N_TS, N_CF, gamma are already dimensionless.
      su2double Inlet_Vars[MAXNVAR] = {};
      for (unsigned short j = 0; j < nVar; ++j)
        Inlet_Vars[j] = Inlet_TurbVars[val_marker][iVertex][j];
      conv_numerics->SetScalarVar(nodes->GetSolution(iPoint), Inlet_Vars);

      /*--- Set various other quantities in the solver class ---*/

      if (dynamic_grid)
        conv_numerics->SetGridVel(geometry->nodes->GetGridVel(iPoint),
                                  geometry->nodes->GetGridVel(iPoint));

      /*--- Compute the residual using an upwind scheme ---*/

      auto residual = conv_numerics->ComputeResidual(config);
      LinSysRes.AddBlock(iPoint, residual);

      /*--- Jacobian contribution for implicit integration ---*/

      if (implicit) Jacobian.AddBlock2Diag(iPoint, residual.jacobian_i);
    }
  }
  END_SU2_OMP_FOR

}

void CTransXU2020Solver::BC_Outlet(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                               CNumerics *visc_numerics, CConfig *config, unsigned short val_marker) {
  BC_Far_Field(geometry, solver_container, conv_numerics, visc_numerics, config, val_marker);
}

void CTransXU2020Solver::LoadRestart(CGeometry** geometry, CSolver*** solver, CConfig* config, int val_iter,
                                  bool val_update_geo) {

  string restart_filename = config->GetSolution_FileName();

  /*--- To make this routine safe to call in parallel most of it can only be executed by one thread. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    /*--- Read the restart data from either an ASCII or binary SU2 file. ---*/

    if (config->GetRead_Binary_Restart()) {
      restart_filename = config->GetFilename(restart_filename, "", val_iter);
      Read_SU2_Restart_Binary(geometry[MESH_0], config, restart_filename);
    } else {
      restart_filename = config->GetFilename(restart_filename, "", val_iter);
      Read_SU2_Restart_ASCII(geometry[MESH_0], config, restart_filename);
    }

    /*--- Skip flow variables ---*/

    unsigned short skipVars = nDim + solver[MESH_0][FLOW_SOL]->GetnVar() + solver[MESH_0][TURB_SOL] ->GetnVar();

    /*--- Adjust the number of solution variables in the incompressible
     restart. We always carry a space in nVar for the energy equation in the
     mean flow solver, but we only write it to the restart if it is active.
     Therefore, we must reduce skipVars here if energy is inactive so that
     the turbulent variables are read correctly. ---*/

    const bool incompressible = (config->GetKind_Regime() == ENUM_REGIME::INCOMPRESSIBLE);
    const bool energy = config->GetEnergy_Equation();
    const bool weakly_coupled_heat = config->GetWeakly_Coupled_Heat();

    if (incompressible && ((!energy) && (!weakly_coupled_heat))) skipVars--;

    // Field names include Point_ID at index 0 in both ASCII and binary readers.
    const char* expected[] = {"XU_N_TS", "XU_N_CF", "XU_GAMMA"};
    if (Restart_Vars[1] < skipVars + 3 || fields.size() < skipVars + 4)
      SU2_MPI::Error("XU2020 restart is missing its three transition fields.", CURRENT_FUNCTION);
    for (unsigned short j = 0; j < 3; ++j)
      if (fields[skipVars + j + 1].find(expected[j]) == string::npos)
        SU2_MPI::Error("XU2020 restart requires ordered fields XU_N_TS, XU_N_CF, XU_GAMMA.", CURRENT_FUNCTION);

    /*--- Load data from the restart into correct containers. ---*/

    unsigned long counter = 0;
    for (auto iPoint_Global = 0ul; iPoint_Global < geometry[MESH_0]->GetGlobal_nPointDomain(); iPoint_Global++) {
      /*--- Retrieve local index. If this node from the restart file lives
       on the current processor, we will load and instantiate the vars. ---*/

      const auto iPoint_Local = geometry[MESH_0]->GetGlobal_to_Local_Point(iPoint_Global);

      if (iPoint_Local > -1) {
        /*--- We need to store this point's data, so jump to the correct
         offset in the buffer of data from the restart file and load it. ---*/

        const auto index = counter * Restart_Vars[1] + skipVars;
        for (auto iVar = 0u; iVar < nVar; iVar++) {
          const auto value = Restart_Data[index + iVar];
          if (!std::isfinite(SU2_TYPE::GetValue(value)) || value < lowerlimit[iVar] || value > upperlimit[iVar])
            SU2_MPI::Error("XU2020 restart contains a non-finite or out-of-bounds transition scalar.", CURRENT_FUNCTION);
          nodes->SetSolution(iPoint_Local, iVar, value);
        }
        /*--- Increment the overall counter for how many points have been loaded. ---*/
        counter++;
      }
    }

    /*--- Detect a wrong solution file ---*/

    if (counter != nPointDomain) {
      SU2_MPI::Error(string("The solution file ") + restart_filename + string(" does not match with the mesh file!\n") +
                         string("This can be caused by empty lines at the end of the file."),
                     CURRENT_FUNCTION);
    }

  }  // end SU2_OMP_MASTER, pre and postprocessing are thread-safe.
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- MPI solution and compute the eddy viscosity ---*/

  solver[MESH_0][TRANS_SOL]->InitiateComms(geometry[MESH_0], config, MPI_QUANTITIES::SOLUTION);
  solver[MESH_0][TRANS_SOL]->CompleteComms(geometry[MESH_0], config, MPI_QUANTITIES::SOLUTION);

  /*--- For turbulent+species simulations the solver Pre-/Postprocessing is done by the species solver. ---*/
  if (config->GetKind_Species_Model() == SPECIES_MODEL::NONE) {
    solver[MESH_0][FLOW_SOL]->Preprocessing(geometry[MESH_0], solver[MESH_0], config, MESH_0, NO_RK_ITER,
                                            RUNTIME_FLOW_SYS, false);
    solver[MESH_0][TURB_SOL]->Postprocessing(geometry[MESH_0], solver[MESH_0], config, MESH_0);
    solver[MESH_0][TRANS_SOL]->Postprocessing(geometry[MESH_0], solver[MESH_0], config, MESH_0);
  }

  /*--- Interpolate the solution down to the coarse multigrid levels ---*/

  for (auto iMesh = 1u; iMesh <= config->GetnMGLevels(); iMesh++) {

    MultigridRestriction(*geometry[iMesh - 1], solver[iMesh - 1][TRANS_SOL]->GetNodes()->GetSolution(),
                         *geometry[iMesh], solver[iMesh][TRANS_SOL]->GetNodes()->GetSolution());
    solver[iMesh][TRANS_SOL]->InitiateComms(geometry[iMesh], config, MPI_QUANTITIES::SOLUTION);
    solver[iMesh][TRANS_SOL]->CompleteComms(geometry[iMesh], config, MPI_QUANTITIES::SOLUTION);

    if (config->GetKind_Species_Model() == SPECIES_MODEL::NONE) {
      solver[iMesh][FLOW_SOL]->Preprocessing(geometry[iMesh], solver[iMesh], config, iMesh, NO_RK_ITER, RUNTIME_FLOW_SYS,
                                            false);
      solver[iMesh][TRANS_SOL]->Postprocessing(geometry[iMesh], solver[iMesh], config, iMesh);
    }
  }

  /*--- Go back to single threaded execution. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    /*--- Delete the class memory that is used to load the restart. ---*/

    Restart_Vars.clear();
    Restart_Data.clear();
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

}
