#!/usr/bin/env python
##############################################################################
#
# pyobjcryst        Complex Modeling Initiative
#                   (c) 2018 Brookhaven Science Associates,
#                   Brookhaven National Laboratory.
#                   All rights reserved.
#
# File coded by:    Pavol Juhas
#
# See AUTHORS.txt for a list of people who contributed.
# See LICENSE.txt for license information.
#
##############################################################################
"""Unit tests for pyobjcryst.powderpattern (with indexing &"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from testutils import makeCrystal, makeScatterer

from pyobjcryst import ObjCrystException
from pyobjcryst.indexing import CrystalCentering, CrystalSystem, quick_index
from pyobjcryst.powderpattern import (
    PowderPattern,
    SpaceGroupExplorer,
    TextureMarchDollase,
)
from pyobjcryst.radiation import RadiationType, WavelengthType
from pyobjcryst.reflectionprofile import ReflectionProfileType

# ----------------------------------------------------------------------------


class TestRoutines(unittest.TestCase):
    pass
    # def test_CreatePowderPatternFromCIF(self):  assert False


# End of class TestRoutines

# ----------------------------------------------------------------------------


class TestPowderPattern(unittest.TestCase):

    @pytest.fixture(autouse=True)
    def prepare_fixture(self, loadcifdata):
        self.loadcifdata = loadcifdata

    def setUp(self):
        self.pp = PowderPattern()
        return

    def test___init__(self):
        self.assertEqual(0, self.pp.GetNbPowderPatternComponent())
        self.assertEqual(0, len(self.pp.GetPowderPatternX()))
        self.assertEqual(0, len(self.pp.GetPowderPatternObs()))
        self.assertEqual(0, len(self.pp.GetPowderPatternCalc()))
        return

    # def test_AddPowderPatternBackground(self):  assert False
    # def test_AddPowderPatternDiffraction(self):  assert False
    # def test_FitScaleFactorForIntegratedR(self):  assert False
    # def test_FitScaleFactorForIntegratedRw(self):  assert False
    # def test_FitScaleFactorForR(self):  assert False
    # def test_FitScaleFactorForRw(self):  assert False
    # def test_GetMaxSinThetaOvLambda(self):  assert False
    # def test_GetNbPowderPatternComponent(self):  assert False
    # def test_GetPowderPatternCalc(self):  assert False
    # def test_GetPowderPatternComponent(self):  assert False

    def test_GetPowderPatternObs(self):
        self.assertTrue(np.array_equal([], self.pp.GetPowderPatternObs()))
        return

    def test_GetPowderPatternX(self):
        self.assertTrue(np.array_equal([], self.pp.GetPowderPatternX()))
        return

    def test_AddPowderPatternDiffraction_rollback_on_prepare_error(self):
        pp = self.pp
        crystal = makeCrystal(*makeScatterer())
        pp.SetWavelength(1.54056)
        # Keep the 2theta window below the first reflection so setup raises
        # and we can verify the failed diffraction component is not retained.
        pp.SetPowderPatternPar(np.deg2rad(0.1), np.deg2rad(0.01), 41)

        with self.assertRaisesRegex(ObjCrystException, "no reflections"):
            pp.AddPowderPatternDiffraction(crystal)

        self.assertEqual(0, pp.GetNbPowderPatternComponent())
        return

    # def test_GetScaleFactor(self):  assert False
    # def test_ImportPowderPattern2ThetaObs(self):  assert False
    # def test_ImportPowderPattern2ThetaObsSigma(self):  assert False
    # def test_ImportPowderPatternFullprof(self):  assert False
    # def test_ImportPowderPatternFullprof4(self):  assert False
    # def test_ImportPowderPatternGSAS(self):  assert False
    # def test_ImportPowderPatternILL_D1A5(self):  assert False
    # def test_ImportPowderPatternMultiDetectorLLBG42(self):  assert False
    # def test_ImportPowderPatternPSI_DMC(self):  assert False
    # def test_ImportPowderPatternSietronicsCPI(self):  assert False
    # def test_ImportPowderPatternTOF_ISIS_XYSigma(self):  assert False
    # def test_ImportPowderPatternXdd(self):  assert False
    # def test_Prepare(self):  assert False
    # def test_SetEnergy(self):  assert False
    # def test_SetMaxSinThetaOvLambda(self):  assert False

    def test_SetPowderPatternObs(self):
        pp = self.pp
        obs = np.array([1.0, 3.0, 7.0])
        self.assertRaises(ObjCrystException, pp.SetPowderPatternObs, obs)
        pp.SetPowderPatternPar(0, 0.5, 3)
        pp.SetPowderPatternObs(obs)
        self.assertTrue(np.array_equal(obs, pp.GetPowderPatternObs()))
        pp.SetPowderPatternObs(list(obs)[::-1])
        self.assertTrue(np.array_equal(obs[::-1], pp.GetPowderPatternObs()))
        return

    def test_SetPowderPatternObsSigma(self):
        pp = self.pp
        obs = np.array([1.0, 3.0, 7.0])
        sig = np.array([1.0, 2.0, 3.0])
        self.assertRaises(ObjCrystException, pp.SetPowderPatternObsSigma, sig)
        pp.SetPowderPatternPar(0, 0.5, 3)
        pp.SetPowderPatternObs(obs)
        pp.SetPowderPatternObsSigma(sig)
        self.assertTrue(np.array_equal(sig, pp.GetPowderPatternObsSigma()))
        return

    def test_SetPowderPatternPar(self):
        pp = self.pp
        pp.SetPowderPatternPar(0, 0.25, 5)
        tth = np.linspace(0, 1, 5)
        self.assertTrue(np.array_equal(tth, pp.GetPowderPatternX()))
        pp.SetPowderPatternPar(0, 0.25, 0)
        self.assertEqual(0, len(pp.GetPowderPatternX()))
        return

    def test_SetPowderPatternX(self):
        pp = self.pp
        tth0 = np.array([0, 0.1, 0.3, 0.7])
        tth1 = np.array([0, 0.1, 0.3, 0.7, 0.75, 0.77, 0.80])
        pp.SetPowderPatternX(tth0)
        self.assertTrue(np.array_equal(tth0, pp.GetPowderPatternX()))
        pp.SetPowderPatternX(list(tth1))
        self.assertTrue(np.array_equal(tth1, pp.GetPowderPatternX()))
        pp.SetPowderPatternX(tuple(2 * tth0))
        self.assertTrue(np.array_equal(2 * tth0, pp.GetPowderPatternX()))
        return

    def test_SetPowderPatternXempty(self):
        pp = self.pp
        pp.SetPowderPatternX([0, 0.1, 0.2, 0.3])
        pp.SetPowderPatternX([])
        self.assertEqual(0, len(pp.GetPowderPatternX()))
        return

    def test_SetWavelength(self):
        pp = self.pp
        pp.SetWavelength(1.2345)
        self.assertAlmostEqual(pp.GetWavelength(), 1.2345, places=4)

    def test_SetWavelengthXrayTube(self):
        pp = self.pp
        t = pp.GetRadiation().GetWavelengthType()
        w = pp.GetWavelength()
        pp.SetWavelength("Cu")
        self.assertAlmostEqual(pp.GetWavelength(), 1.5418, places=4)
        self.assertEqual(
            pp.GetRadiation().GetWavelengthType(),
            WavelengthType.WAVELENGTH_ALPHA12,
        )
        pp.GetRadiation().SetWavelengthType(t)
        pp.SetWavelength(w)

    def test_SetRadiationType(self):
        pp = self.pp
        t = pp.GetRadiationType()
        pp.SetRadiationType(RadiationType.RAD_NEUTRON)
        self.assertEqual(pp.GetRadiationType(), RadiationType.RAD_NEUTRON)
        pp.SetRadiationType(t)

    def test_GetClassName(self):
        # Regression test: PowderPatternDiffraction/PowderPatternBackground
        # nanobind-inherit from ScatteringData/PowderPatternComponent rather
        # than RefinableObj directly (RefinableObj is a *virtual* base of
        # both, see nanobind_migration_notes.md); GetName/SetName/FixAllPar/
        # UnFixAllPar were rebound manually to compensate, but GetClassName
        # was missed, so it raised AttributeError -- surfaced via
        # PowderPattern.plot(hkl=True), which calls GetClassName() on every
        # component to build the phase legend. Nanobind-specific; no
        # equivalent needed upstream (Boost.Python didn't have this bug).
        c = self.loadcifdata("paracetamol.cif")
        p = PowderPattern()
        p.SetWavelength(0.7)
        x = np.linspace(0, 40, 8001)
        p.SetPowderPatternX(np.deg2rad(x))
        p.SetPowderPatternObs(np.ones_like(x))
        pd = p.AddPowderPatternDiffraction(c)
        bg = p.AddPowderPatternBackground()
        self.assertEqual("PowderPatternDiffraction", pd.GetClassName())
        self.assertEqual("PowderPatternBackground", bg.GetClassName())
        for i in range(p.GetNbPowderPatternComponent()):
            comp = p.GetPowderPatternComponent(i)
            self.assertIn(
                comp.GetClassName(),
                ("PowderPatternDiffraction", "PowderPatternBackground"),
            )

    def test_quick_fit(self):
        c = self.loadcifdata("paracetamol.cif")
        p = PowderPattern()
        p.SetWavelength(0.7)
        x = np.linspace(0, 40, 8001)
        p.SetPowderPatternX(np.deg2rad(x))
        p.SetPowderPatternObs(np.ones_like(x))
        pd = p.AddPowderPatternDiffraction(c)
        pd.SetReflectionProfilePar(
            ReflectionProfileType.PROFILE_PSEUDO_VOIGT, 1e-6
        )
        # p.plot(hkl=True)
        calc = p.GetPowderPatternCalc()
        obs = np.random.poisson(calc * 1e5 / calc.max() + 50).astype(
            np.float64
        )
        p.SetPowderPatternObs(obs)
        p.SetMaxSinThetaOvLambda(0.3)
        p.quick_fit_profile(auto_background=True, verbose=False, plot=False)

    def test_quick_fit_profile_displ_transl_unfixes_refinement_parameters(
        self,
    ):
        fake_powder_pattern = MagicMock()
        fake_diffraction = MagicMock()
        fake_lsqr = MagicMock()
        fake_lsqr.GetNbParNotFixed.return_value = 0
        fake_lsq = MagicMock()
        fake_lsq.GetCompiledRefinedObj.return_value = fake_lsqr

        with patch("pyobjcryst.powderpattern.LSQ", return_value=fake_lsq):
            PowderPattern.quick_fit_profile(
                fake_powder_pattern,
                pdiff=fake_diffraction,
                auto_background=False,
                init_profile=False,
                plot=False,
                zero=False,
                constant_width=False,
                width=False,
                eta=False,
                cell=False,
                asym=False,
                backgd=False,
                displ_transl=True,
                verbose=False,
            )

        displ_transl_calls = [
            call.args
            for call in fake_lsq.SetParIsFixed.call_args_list
            if call.args[0] in ("2ThetaDispl", "2ThetaTransp")
        ]
        self.assertEqual(
            displ_transl_calls,
            [("2ThetaDispl", False), ("2ThetaTransp", False)],
        )

    def test_peaklist_index(self):
        c = self.loadcifdata("paracetamol.cif")
        p = PowderPattern()
        p.SetWavelength(0.7)
        x = np.linspace(0, 40, 16001)
        p.SetPowderPatternX(np.deg2rad(x))
        p.SetPowderPatternObs(np.ones_like(x))
        pd = p.AddPowderPatternDiffraction(c)
        pd.SetReflectionProfilePar(
            ReflectionProfileType.PROFILE_PSEUDO_VOIGT, 1e-7
        )
        # p.plot(hkl=True)
        calc = p.GetPowderPatternCalc()
        obs = np.random.poisson(calc * 1e6 / calc.max() + 50).astype(
            np.float64
        )
        p.SetPowderPatternObs(obs)
        p.SetMaxSinThetaOvLambda(0.2)
        p.FitScaleFactorForIntegratedRw()
        pl = p.FindPeaks()
        ex = quick_index(pl, verbose=False)
        sols = ex.GetSolutions()
        self.assertGreater(len(sols), 0)
        ruc = sols[0][0]
        # Check lattice type
        self.assertEqual(ruc.centering, CrystalCentering.LATTICE_P)
        self.assertEqual(ruc.lattice, CrystalSystem.MONOCLINIC)
        # Cell volume
        self.assertAlmostEqual(
            ruc.DirectUnitCell()[-1], c.GetVolume(), delta=5
        )

    def test_spacegroup_explorer(self):
        c = self.loadcifdata("paracetamol.cif")
        p = PowderPattern()
        p.SetWavelength(0.7)
        x = np.linspace(0, 40, 8001)
        p.SetPowderPatternX(np.deg2rad(x))
        p.SetPowderPatternObs(np.ones_like(x))
        pd = p.AddPowderPatternDiffraction(c)
        pd.SetReflectionProfilePar(
            ReflectionProfileType.PROFILE_PSEUDO_VOIGT, 1e-6, 0, 0, 0, 0
        )
        # p.plot(hkl=True)
        calc = p.GetPowderPatternCalc()
        obs = np.random.poisson(calc * 1e6 / calc.max() + 50).astype(
            np.float64
        )
        p.SetPowderPatternObs(obs)
        # NB: with max(stol)=0.2 this fails and best result is P1
        p.SetMaxSinThetaOvLambda(0.3)
        # Do the profile optimisation in P1
        pd.GetCrystal().GetSpaceGroup().ChangeSpaceGroup("P1")
        p.FitScaleFactorForIntegratedRw()
        p.quick_fit_profile(
            auto_background=True, init_profile=False, verbose=False, plot=False
        )

        spgex = SpaceGroupExplorer(pd)
        spgex.Run("P 1 21/c 1")
        spgex.RunAll(verbose=False)
        spg = spgex.GetScores()[0]  # noqa F841
        # This fails about XX% of the time (fit not converging well enough ?)
        # self.assertEqual(spg.hermann_mauguin, 'P 1 21/c 1')
        # if True:  #spg.hermann_mauguin != 'P 1 21/c 1':
        #     print()
        #     for s in spgex.GetScores():
        #         print(s)

    def test_update_nbrefl(self):
        c = self.loadcifdata("paracetamol.cif")
        p = PowderPattern()
        p.SetWavelength(1.5)
        x = np.linspace(0, 40, 4000)
        p.SetPowderPatternX(np.deg2rad(x))
        p.SetPowderPatternObs(np.ones_like(x))
        pd = p.AddPowderPatternDiffraction(c)
        p.GetPowderPatternCalc()
        self.assertEqual(pd.GetNbRefl(), 89)
        # Change lattice parameter, the reflection list is updated
        # during the next powder pattern calculation
        c.a *= 1.1
        p.GetPowderPatternCalc()
        self.assertEqual(pd.GetNbRefl(), 92)
        # Change the spacegroup, the reflection list is updated
        # during the next powder pattern calculation
        c.GetSpaceGroup().ChangeSpaceGroup("P1")
        p.GetPowderPatternCalc()
        self.assertEqual(pd.GetNbRefl(), 187)

    # def test_SetScaleFactor(self):  assert False


# End of class TestPowderPattern

# ----------------------------------------------------------------------------


class _PowderPatternComponentFixtureMixin:
    """Shared setUp for the three test classes below: a PowderPattern
    with one real PowderPatternBackground and one real
    PowderPatternDiffraction attached, mirroring
    TestPowderPattern.test_GetClassName's setup.

    Both PowderPatternComponent and ScatteringData inherit RefinableObj
    virtually in C++ (and PowderPatternDiffraction inherits
    PowderPatternComponent virtually *again*, on top of ScatteringData
    non-virtually) -- see nanobind_migration_notes.md's "Follow-up"
    section -- so neither class is directly instantiable from Python;
    these fixtures exercise the forwarding fix through real, concrete
    PowderPatternComponent-family objects instead.
    """

    @pytest.fixture(autouse=True)
    def prepare_fixture(self, loadcifdata):
        self.loadcifdata = loadcifdata

    def setUp(self):
        c = self.loadcifdata("paracetamol.cif")
        self.pp = PowderPattern()
        self.pp.SetWavelength(0.7)
        x = np.linspace(0, 40, 8001)
        self.pp.SetPowderPatternX(np.deg2rad(x))
        self.pp.SetPowderPatternObs(np.ones_like(x))
        self.bg = self.pp.AddPowderPatternBackground()
        self.diff = self.pp.AddPowderPatternDiffraction(c)


class TestPowderPatternComponent(
    _PowderPatternComponentFixtureMixin, unittest.TestCase
):

    def test_GetParentPowderPattern(self):
        self.assertIs(self.pp, self.bg.GetParentPowderPattern())
        self.assertIs(self.pp, self.diff.GetParentPowderPattern())

    def test_refinableobj_forwarding(self):
        """PowderPatternComponent inherits RefinableObj virtually; only
        GetName/SetName/GetClassName/FixAllPar/UnFixAllPar were
        reachable before the forwarding fix (see test_GetClassName
        above, which covers GetClassName specifically) -- exercise the
        rest here."""
        self.bg.SetName("mybg")
        self.assertEqual("mybg", self.bg.GetName())
        self.bg.FixAllPar()
        self.bg.UnFixAllPar()
        self.bg.BeginOptimization()
        self.bg.EndOptimization()
        self.assertEqual(0.0, self.bg.GetLogLikelihood())
        self.bg.UpdateDisplay()


# End of class TestPowderPatternComponent

# ----------------------------------------------------------------------------


class TestPowderPatternBackground(
    _PowderPatternComponentFixtureMixin, unittest.TestCase
):
    # def test___init__(self):  assert False
    # def test_FixParametersBeyondMaxresolution(self):  assert False
    # def test_GetPowderPatternCalc(self):  assert False
    # def test_ImportUserBackground(self):  assert False
    # def test_OptimizeBayesianBackground(self):  assert False
    # def test_SetInterpPoints(self):  assert False

    def test_refinableobj_forwarding(self):
        import io

        self.bg.SetName("bg_xml_test")
        buf = io.StringIO()
        self.bg.XMLOutput(buf)
        self.assertIn("<PowderPatternBackground", buf.getvalue())


# End of class TestPowderPatternBackground

# ----------------------------------------------------------------------------


class TestPowderPatternDiffraction(
    _PowderPatternComponentFixtureMixin, unittest.TestCase
):
    # def test___init__(self):  assert False
    # def test_ExtractLeBail(self):  assert False
    # def test_GetExtractionMode(self):  assert False
    # def test_GetNbReflBelowMaxSinThetaOvLambda(self):  assert False
    # def test_GetPowderPatternCalc(self):  assert False
    # def test_GetProfile(self):  assert False
    # def test_SetCrystal(self):  assert False
    # def test_SetExtractionMode(self):  assert False
    # def test_SetReflectionProfilePar(self):  assert False

    def test_refinableobj_forwarding(self):
        """PowderPatternDiffraction reaches RefinableObj via
        ScatteringData (non-virtual, already a correct nanobind base) --
        confirm the forwarding applied to ScatteringData actually
        cascades here rather than assuming it does."""
        self.diff.FixAllPar()
        self.diff.UnFixAllPar()
        self.assertEqual(0.0, self.diff.GetLogLikelihood())
        self.diff.UpdateDisplay()

    def test_X2XCorrPhase_flat_detector_displacement(self):
        """X2XCorrPhase returns the corrected 2theta for a flat-detector
        displacement offset on this phase."""
        pp = PowderPattern()
        pp.SetWavelength(1.54056)
        pp.SetPowderPatternPar(np.deg2rad(5), np.deg2rad(0.1), 851)
        crystal = makeCrystal(*makeScatterer())
        pdiff = pp.AddPowderPatternDiffraction(crystal)

        x = np.deg2rad(30)
        self.assertAlmostEqual(pdiff.X2XCorrPhase(x), x)

        phase_ratio = 1e-4
        pdiff.GetPar("2ThetaFlatDetDispRatioPhase").SetValue(phase_ratio)
        expected = x + np.arctan(
            phase_ratio
            * np.sin(2 * x)
            / (2 - 2 * phase_ratio * np.sin(x) ** 2)
        )
        self.assertAlmostEqual(pdiff.X2XCorrPhase(x), expected)

        pattern_ratio = 2e-4
        pp.GetPar("2ThetaFlatDetDispRatio").SetValue(pattern_ratio)
        total_ratio = phase_ratio + pattern_ratio
        expected = x + np.arctan(
            total_ratio
            * np.sin(2 * x)
            / (2 - 2 * total_ratio * np.sin(x) ** 2)
        )
        self.assertAlmostEqual(pdiff.X2XCorrPhase(x), expected)

    def _make_extraction_pattern(self):
        pp = PowderPattern()
        pp.SetWavelength(0.7)
        x = np.deg2rad(np.linspace(5, 60, 2201))
        pp.SetPowderPatternX(x)
        pp.SetPowderPatternObs(np.ones_like(x))
        pdiff = pp.AddPowderPatternDiffraction(makeCrystal(*makeScatterer()))
        pdiff.SetReflectionProfilePar(
            ReflectionProfileType.PROFILE_PSEUDO_VOIGT, 1e-5
        )
        pdiff.SetExtractionMode(extract=True, init=True)
        return pp, pdiff

    def test_SetFhklObsSq(self):
        pp, pdiff = self._make_extraction_pattern()
        pdiff.ExtractLeBail(1)
        f2 = np.array(pdiff.GetFhklObsSq(), copy=True)

        new_pp, new_pdiff = self._make_extraction_pattern()
        new_pdiff.SetFhklObsSq(f2)
        self.assertTrue(np.allclose(new_pdiff.GetFhklObsSq(), f2))
        list_pp, list_pdiff = self._make_extraction_pattern()
        list_pdiff.SetFhklObsSq(f2.tolist())
        self.assertTrue(np.allclose(list_pdiff.GetFhklObsSq(), f2))

        # the calculated pattern follows the set intensities, also when it was
        # calculated before
        self.assertTrue(
            np.allclose(
                new_pp.GetPowderPatternCalc(), pp.GetPowderPatternCalc()
            )
        )
        new_pdiff.SetFhklObsSq(2.0 * f2)
        self.assertTrue(
            np.allclose(
                new_pp.GetPowderPatternCalc(), 2.0 * pp.GetPowderPatternCalc()
            )
        )

        with self.assertRaises(ObjCrystException):
            new_pdiff.SetFhklObsSq(f2[:-1])
        with self.assertRaises(ObjCrystException):
            new_pdiff.SetFhklObsSq(-f2)

    def test_pattern_from_reflection_profiles(self):
        """In extraction mode, the calculated pattern of a phase is the
        sum of |F|^2 * correction * multiplicity * profile over its
        reflections."""
        pp, pdiff = self._make_extraction_pattern()
        n_refl = pdiff.GetNbReflBelowMaxSinThetaOvLambda()
        rng = np.random.default_rng(0)
        f2 = rng.uniform(1.0, 100.0, n_refl)
        pdiff.SetFhklObsSq(f2)
        calc = np.array(pdiff.GetPowderPatternCalc(), copy=True)

        intensity = (
            f2
            * pdiff.GetIntensityCorr()[:n_refl]
            * pdiff.GetMultiplicity()[:n_refl]
        )
        rebuilt = np.zeros_like(calc)
        n_profiles = 0
        for i in range(n_refl):
            first, profile = pdiff.GetReflProfile(i)
            rebuilt[first : first + len(profile)] += intensity[i] * profile
            n_profiles += len(profile) > 0
        self.assertGreater(n_profiles, 5)
        self.assertTrue(
            np.allclose(rebuilt, calc, rtol=1e-10, atol=1e-12 * calc.max())
        )

        with self.assertRaises(ObjCrystException):
            pdiff.GetReflProfile(pdiff.GetNbRefl())


# End of class TestPowderPatternDiffraction

# ----------------------------------------------------------------------------


def build_textured_pattern(crystal, phases):
    """Return an X-ray powder pattern of crystal with March-Dollase
    phases."""
    pattern = PowderPattern()
    pattern.SetWavelength(1.54)
    x = np.deg2rad(np.linspace(5, 40, 2001))
    pattern.SetPowderPatternX(x)
    pattern.SetPowderPatternObs(np.ones_like(x))
    diffraction = pattern.AddPowderPatternDiffraction(crystal)
    texture = diffraction.GetTextureMarchDollase()
    for phase in phases:
        texture.AddPhase(*phase)
    return pattern


@pytest.mark.parametrize(
    "phases, expected_par_names",
    [
        # Test that AddPhase stores a texture phase and its refinable
        # parameters
        # C1: One phase with a fraction, March coefficient and hkl is
        # added.
        # Expected: The getters return the phase's values, and its five
        # parameters are named with the suffix _0.
        (
            [(1.0, 0.5, 0, 0, 1)],
            ["Fraction_0", "MarchCoeff_0", "H_0", "K_0", "L_0"],
        ),
        # C2: Two phases are added.
        # Expected: The getters return each phase's values, and the second
        # phase's parameters are named with the suffix _1.
        (
            [(0.7, 0.5, 0, 0, 1), (0.3, 2.0, 1, 1, 0)],
            [
                "Fraction_0",
                "MarchCoeff_0",
                "H_0",
                "K_0",
                "L_0",
                "Fraction_1",
                "MarchCoeff_1",
                "H_1",
                "K_1",
                "L_1",
            ],
        ),
    ],
)
def test_add_phase(loadcifdata, phases, expected_par_names):
    crystal = loadcifdata("paracetamol.cif")
    pattern = build_textured_pattern(crystal, phases)
    texture = pattern.GetPowderPatternComponent(0).GetTextureMarchDollase()
    actual_type = type(texture)
    expected_type = TextureMarchDollase
    actual_phases = [
        (
            texture.GetFraction(i),
            texture.GetMarchCoeff(i),
            texture.GetPhaseH(i),
            texture.GetPhaseK(i),
            texture.GetPhaseL(i),
        )
        for i in range(texture.GetNbPhase())
    ]
    expected_phases = phases
    actual_par_names = [
        texture.GetPar(i).GetName() for i in range(texture.GetNbPar())
    ]
    assert actual_type == expected_type
    assert actual_phases == [pytest.approx(e) for e in expected_phases]
    assert actual_par_names == expected_par_names


@pytest.mark.parametrize(
    "initial_phases, method_name, method_args, expected_phases",
    [
        # Test that changing the texture of an existing pattern
        # recalculates it
        # C1: A phase is added to an untextured pattern.
        # Expected: The pattern equals one built with that phase.
        ([], "AddPhase", (1.0, 0.5, 0, 0, 1), [(1.0, 0.5, 0, 0, 1)]),
        # C2: SetPhasePar changes the March coefficient of a phase.
        # Expected: The pattern equals one built with the new March
        # coefficient.
        (
            [(1.0, 0.5, 0, 0, 1)],
            "SetPhasePar",
            (0, 1.0, 2.0, 0, 0, 1),
            [(1.0, 2.0, 0, 0, 1)],
        ),
        # C3: DeletePhase removes the second of two phases.
        # Expected: The pattern equals one built with only the first phase.
        (
            [(0.7, 0.5, 0, 0, 1), (0.3, 2.0, 1, 1, 0)],
            "DeletePhase",
            (1,),
            [(0.7, 0.5, 0, 0, 1)],
        ),
    ],
)
def test_get_powder_pattern_calc_after_texture_change(
    loadcifdata, initial_phases, method_name, method_args, expected_phases
):
    crystal = loadcifdata("paracetamol.cif")
    pattern = build_textured_pattern(crystal, initial_phases)
    pattern.GetPowderPatternCalc()
    texture = pattern.GetPowderPatternComponent(0).GetTextureMarchDollase()
    getattr(texture, method_name)(*method_args)
    actual_calc = pattern.GetPowderPatternCalc()
    expected_calc = build_textured_pattern(
        crystal, expected_phases
    ).GetPowderPatternCalc()
    assert np.allclose(actual_calc, expected_calc)


@pytest.mark.parametrize(
    "method_name, method_args",
    [
        # Test texture methods with the index of a phase that does not exist
        # C1: SetPhasePar is called with index 1 on a single-phase texture.
        # Expected: An ObjCrystException is raised.
        ("SetPhasePar", (1, 1.0, 2.0, 0, 0, 1)),
        # C2: DeletePhase is called with index 1 on a single-phase texture.
        # Expected: An ObjCrystException is raised.
        ("DeletePhase", (1,)),
    ],
)
def test_texture_phase_index_out_of_range(
    loadcifdata, method_name, method_args
):
    crystal = loadcifdata("paracetamol.cif")
    pattern = build_textured_pattern(crystal, [(1.0, 0.5, 0, 0, 1)])
    texture = pattern.GetPowderPatternComponent(0).GetTextureMarchDollase()
    with pytest.raises(ObjCrystException):
        getattr(texture, method_name)(*method_args)


@pytest.mark.parametrize(
    "phases, deleted_index, expected_phases, expected_par_names",
    [
        # Test that DeletePhase removes a phase and its refinable parameters
        # C1: The only phase is deleted.
        # Expected: No phase and no parameter remain.
        ([(1.0, 0.5, 0, 0, 1)], 0, [], []),
        # C2: The first of two phases is deleted.
        # Expected: The second phase remains, and its parameters are
        # renamed with the suffix _0.
        (
            [(0.7, 0.5, 0, 0, 1), (0.3, 2.0, 1, 1, 0)],
            0,
            [(0.3, 2.0, 1, 1, 0)],
            ["Fraction_0", "MarchCoeff_0", "H_0", "K_0", "L_0"],
        ),
    ],
)
def test_delete_phase(
    loadcifdata, phases, deleted_index, expected_phases, expected_par_names
):
    crystal = loadcifdata("paracetamol.cif")
    pattern = build_textured_pattern(crystal, phases)
    texture = pattern.GetPowderPatternComponent(0).GetTextureMarchDollase()
    texture.DeletePhase(deleted_index)
    actual_phases = [
        (
            texture.GetFraction(i),
            texture.GetMarchCoeff(i),
            texture.GetPhaseH(i),
            texture.GetPhaseK(i),
            texture.GetPhaseL(i),
        )
        for i in range(texture.GetNbPhase())
    ]
    actual_par_names = [
        texture.GetPar(i).GetName() for i in range(texture.GetNbPar())
    ]
    assert actual_phases == [pytest.approx(e) for e in expected_phases]
    assert actual_par_names == expected_par_names


def assert_par_invalidated(par):
    """Assert that the RefinablePar wrapper can no longer be used."""
    with pytest.warns(RuntimeWarning, match="uninitialized"):
        with pytest.raises(TypeError):
            par.GetValue()


def test_delete_phase_invalidates_held_pars(loadcifdata):
    # Test that DeletePhase invalidates wrappers of the deleted parameters
    # Expected: Deleted parameters raise TypeError, the other phase's
    # parameters stay usable.
    crystal = loadcifdata("paracetamol.cif")
    pattern = build_textured_pattern(
        crystal, [(0.7, 0.5, 0, 0, 1), (0.3, 2.0, 1, 1, 0)]
    )
    texture = pattern.GetPowderPatternComponent(0).GetTextureMarchDollase()
    held = [texture.GetPar(i) for i in range(texture.GetNbPar())]
    texture.DeletePhase(0)
    for par in held[:5]:
        assert_par_invalidated(par)
    assert held[5].GetValue() == pytest.approx(0.3)
    assert texture.GetPar("Fraction_0").GetValue() == pytest.approx(0.3)
    assert pattern.GetPowderPatternCalc().max() > 0


def test_background_set_interp_points_invalidates_held_pars():
    # Test that SetInterpPoints invalidates wrappers of the old
    # interpolation point parameters, whose values it reallocates
    # Expected: Old Background_Point pars raise TypeError, new pars work.
    pattern = PowderPattern()
    x = np.deg2rad(np.linspace(5, 40, 101))
    pattern.SetPowderPatternX(x)
    pattern.SetPowderPatternObs(np.ones_like(x))
    background = pattern.AddPowderPatternBackground()
    background.SetInterpPoints(np.deg2rad([5.0, 20.0, 40.0]), np.ones(3))
    held = background.GetPar("Background_Point_1")
    background.SetInterpPoints(np.deg2rad(np.linspace(5, 40, 50)), np.ones(50))
    assert_par_invalidated(held)
    par = background.GetPar("Background_Point_3")
    par.SetValue(2.0)
    assert par.GetValue() == 2.0
    assert pattern.GetPowderPatternCalc().max() > 0


def test_get_powder_pattern_calc_after_march_coeff_par_change(loadcifdata):
    # Test refining the March coefficient through its RefinablePar
    # Expected: The pattern equals one built with the new March
    # coefficient.
    crystal = loadcifdata("paracetamol.cif")
    pattern = build_textured_pattern(crystal, [(1.0, 0.5, 0, 0, 1)])
    pattern.GetPowderPatternCalc()
    texture = pattern.GetPowderPatternComponent(0).GetTextureMarchDollase()
    texture.GetPar("MarchCoeff_0").SetValue(2.0)
    actual_calc = pattern.GetPowderPatternCalc()
    expected_calc = build_textured_pattern(
        crystal, [(1.0, 2.0, 0, 0, 1)]
    ).GetPowderPatternCalc()
    assert np.allclose(actual_calc, expected_calc)


if __name__ == "__main__":
    unittest.main()
