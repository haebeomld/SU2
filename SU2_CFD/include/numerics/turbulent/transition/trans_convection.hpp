/*!
 * \file trans_convection.hpp
 * \brief Delarations of numerics classes for discretization of
 *        convective fluxes in transition problems.
 * \author S. Kang
 * \version 8.2.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2025, SU2 Contributors (cf. AUTHORS.md)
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

#pragma once

#include "../turb_convection.hpp"

/*!
 * \class CUpwSca_TransLM
 * \brief Re-use the SST convective fluxes for the scalar upwind discretization of LM transition model equations.
 * \ingroup ConvDiscr
 */
template <class FlowIndices>
using CUpwSca_TransLM  = CUpwSca_TurbSST<FlowIndices>;

/*!
 * \class CUpwSca_TransAFT
 * \brief Re-use the SST convective fluxes for the scalar upwind discretization of AFT transition model equations.
 * \ingroup ConvDiscr
 */
template <class FlowIndices>
using CUpwSca_TransAFT  = CUpwSca_TurbSST<FlowIndices>;

/*! \brief Conservative upwind flux for (N_TS, N_CF, gamma), Xu2020 Eqs. (1), (2), (21). */
template <class FlowIndices>
class CUpwSca_TransXU2020 final : public CUpwScalar<FlowIndices> {
  using Base = CUpwScalar<FlowIndices>;
  void ExtraADPreaccIn() override {}
  void FinishResidualCalc(const CConfig*) override {
    for (unsigned short r = 0; r < 3; ++r) {
      this->Flux[r] = this->a0 * this->V_i[this->idx.Density()] * this->ScalarVar_i[r]
                    + this->a1 * this->V_j[this->idx.Density()] * this->ScalarVar_j[r];
      for (unsigned short c = 0; c < 3; ++c) {
        this->Jacobian_i[r][c] = r == c ? this->a0 : 0.0;
        this->Jacobian_j[r][c] = r == c ? this->a1 : 0.0;
      }
    }
  }
 public:
  CUpwSca_TransXU2020(unsigned short ndim, unsigned short nvar, const CConfig* config)
      : Base(ndim, nvar, config) { this->bounded_scalar = config->GetBounded_Turb(); }
};
