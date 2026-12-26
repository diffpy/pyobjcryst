#!/usr/bin/env python

"""Tests for diffractiondatasinglecrystal module."""

import io
import unittest

import numpy as np

from pyobjcryst.atom import Atom
from pyobjcryst.crystal import Crystal
from pyobjcryst.diffractiondatasinglecrystal import (
    DiffractionDataSingleCrystal,
)
from pyobjcryst.scatteringpower import ScatteringPowerAtom


def make_data():
    """Data with a scale factor of 2, without calculated intensities."""
    crystal = Crystal(5, 6, 7, "P1")
    power = ScatteringPowerAtom("C", "C")
    crystal.AddScatteringPower(power)
    crystal.AddScatterer(Atom(0.1, 0.2, 0.3, "C1", power))
    h, k, l = [x.ravel()[1:] for x in np.mgrid[0:3, 0:3, 0:3]]  # noqa: E741
    one = np.ones(len(h))
    reference = DiffractionDataSingleCrystal(crystal)
    reference.SetWavelength(1.5)
    reference.SetHklIobs(h, k, l, one, one)
    iobs = 2 * reference.GetIcalc()
    data = DiffractionDataSingleCrystal(crystal)
    data.SetWavelength(1.5)
    hkl = reference.GetH(), reference.GetK(), reference.GetL()
    data.SetHklIobs(*hkl, iobs, one)
    return data


class test_single_crystal_data(unittest.TestCase):

    def test_create(self):
        """Test creating a DiffractionDataSingleCrystal object."""
        c = Crystal(3.52, 3.52, 3.52, "225")
        DiffractionDataSingleCrystal(c)

    def test_scale_and_r_before_icalc(self):
        """These crashed before the first calculation."""
        for name in ("FitScaleFactorForRw", "FitScaleFactorForR"):
            data = make_data()
            getattr(data, name)()
            self.assertLess(data.GetRw(), 1e-6)
        for name in ("GetRw", "GetR"):
            data = make_data()
            value = getattr(data, name)()
            self.assertGreater(value, 0.1)
            data.GetIcalc()
            self.assertAlmostEqual(value, getattr(data, name)())

    def test_create_set_hkliobs(self):
        """Test SetHklIobs, SetIobs and SetSigma."""
        c = Crystal(3.1, 3.2, 3.3, "Pmmm")
        d = DiffractionDataSingleCrystal(c)
        n0 = 5
        nb = n0**3
        r = np.arange(1, nb + 1, dtype=np.float64)
        h = r % n0
        l = r // n0**2  # noqa: E741
        k = (r - l * n0**2) // n0
        iobs = np.random.uniform(0, 100, nb)
        sigma = np.sqrt(iobs)

        d.SetHklIobs(h, k, l, iobs, sigma)

        # SetHklIobs sorts reflecions by sin(theta)/lambda, so do the same for comparison
        s = np.sqrt(h**2 / 3.1**2 + k**2 / 3.2**2 + l**2 / 3.3**2) / 2
        idx = np.argsort(s)

        iobs = np.take(iobs, idx)
        sigma = np.take(sigma, idx)
        h = np.take(h, idx)
        k = np.take(k, idx)
        l = np.take(l, idx)  # noqa: E741
        self.assertTrue(np.all(iobs == d.GetIobs()))
        self.assertTrue(np.all(sigma == d.GetSigma()))
        self.assertTrue(np.all(h == d.GetH()))
        self.assertTrue(np.all(k == d.GetK()))
        self.assertTrue(np.all(l == d.GetL()))

        # Set Iobs and sigma individually
        iobs = np.random.uniform(0, 100, nb)
        d.SetIobs(iobs)
        self.assertTrue(np.all(iobs == d.GetIobs()))

        sigma = np.random.uniform(0, 10, nb)
        d.SetSigma(sigma)
        self.assertTrue(np.all(sigma == d.GetSigma()))

    def test_refinableobj_forwarding(self):
        """DiffractionDataSingleCrystal reaches RefinableObj only through
        ScatteringData's C++ virtual base (see nanobind_migration_notes.md's
        "Follow-up: restoring RefinableObj's method surface on virtually-
        inherited classes"); presence-only coverage for the class lives in
        test_virtualbase_forwarding.py -- this exercises actual behaviour."""
        c = Crystal(3.52, 3.52, 3.52, "225")
        d = DiffractionDataSingleCrystal(c)

        d.SetName("mydiff")
        self.assertEqual("mydiff", d.GetName())

        d.FixAllPar()
        d.UnFixAllPar()
        d.BeginOptimization()
        d.EndOptimization()
        self.assertEqual(0.0, d.GetLogLikelihood())
        d.UpdateDisplay()

        buf = io.StringIO()
        d.XMLOutput(buf)
        self.assertIn("<DiffractionDataSingleCrystal", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
