#!/usr/bin/env python
"""Tests for the ObjRegistry bindings."""

import pytest

from pyobjcryst.atom import Atom
from pyobjcryst.crystal import Crystal
from pyobjcryst.diffractiondatasinglecrystal import (
    DiffractionDataSingleCrystal,
    gDiffractionDataSingleCrystalRegistry,
)
from pyobjcryst.globaloptim import MonteCarlo
from pyobjcryst.globals import (
    gCrystalRegistry,
    gOptimizationObjRegistry,
    gPowderPatternRegistry,
    gRefinableObjRegistry,
    gScattererRegistry,
    gTopRefinableObjRegistry,
)
from pyobjcryst.io import (
    xml_cryst_file_load_all_object,
    xml_cryst_file_save_global,
)
from pyobjcryst.powderpattern import PowderPattern
from pyobjcryst.scatteringpower import (
    ScatteringPowerAtom,
    gScatteringPowerRegistry,
)
from pyobjcryst.scatteringpowersphere import ScatteringPowerSphere
from pyobjcryst.zscatterer import GlobalScatteringPower, ZScatterer


@pytest.fixture
def crystal():
    c = Crystal(5, 6, 7, "P222")
    c.SetName("registry-crystal")
    sp = ScatteringPowerAtom("registry-Ni", "Ni", 1.5)
    c.AddScatteringPower(sp)
    c.AddScatterer(Atom(0.1, 0.2, 0.3, "registry-atom", sp))
    return c


def all_access(registry, name):
    """Return the object called `name`, through all access methods."""
    i = registry.Find(name)
    objs = [
        registry.GetObj(i),
        registry.GetObj(name),
        registry[i],
        registry[i : i + 1][0],
        list(registry)[i],
    ]
    # The python GetObj() of some global registries takes a single argument
    if not hasattr(registry, "_GetObj"):
        objs.append(registry.GetObj(name, objs[0].GetClassName()))
    assert len(registry[:]) == len(list(registry)) == len(registry)
    return objs


def check(registry, obj):
    """Check all access methods return the existing Python object."""
    objs = all_access(registry, obj.GetName())
    assert all(o is obj for o in objs)


def test_scattering_power_registry_from_cif(loadcifdata):
    """Objects created in C++, without an existing Python wrapper."""
    c = loadcifdata("paracetamol.cif")
    registry = c.GetScatteringPowerRegistry()
    assert registry.GetNb() > 0
    for i in range(registry.GetNb()):
        sp = registry.GetObj(i)
        assert type(sp) is ScatteringPowerAtom
        assert sp.GetClassName() == "ScatteringPowerAtom"
        for o in all_access(registry, sp.GetName()):
            assert o is sp
        sp.SetBiso(1.25 + i)
        assert registry[i].GetBiso() == pytest.approx(1.25 + i)
    c.GetScatt(0).GetScatteringPower().SetBiso(3.5)
    name = c.GetScatt(0).GetScatteringPower().GetName()
    assert registry.GetObj(name).GetBiso() == pytest.approx(3.5)


def test_scattering_power_registry(crystal):
    sp = crystal.GetScatt(0).GetScatteringPower()
    check(crystal.GetScatteringPowerRegistry(), sp)
    check(gScatteringPowerRegistry, sp)


def test_scattering_power_sphere():
    sphere = ScatteringPowerSphere("registry-sphere", 1.0, 1.0)
    check(gScatteringPowerRegistry, sphere)


def test_global_scattering_power(crystal):
    z = ZScatterer("registry-z", crystal)
    n = len(gScatteringPowerRegistry)
    g = GlobalScatteringPower(z)
    g.SetName("registry-global")
    assert len(gScatteringPowerRegistry) == n + 1
    check(gScatteringPowerRegistry, g)


def test_scatterer_and_crystal_registries(crystal):
    atom = crystal.GetScatt(0)
    check(crystal.GetScattererRegistry(), atom)
    check(gScattererRegistry, atom)
    check(gCrystalRegistry, crystal)


def test_refinableobj_registries(crystal):
    atom = crystal.GetScatt(0)
    sp = atom.GetScatteringPower()
    check(gTopRefinableObjRegistry, crystal)
    for obj in (crystal, atom, sp):
        check(gRefinableObjRegistry, obj)
    check(crystal.GetSubObjRegistry(), atom)
    check(crystal.GetSubObjRegistry(), sp)
    check(sp.GetClientRegistry(), crystal)


def test_single_crystal_data(crystal):
    data = DiffractionDataSingleCrystal(crystal)
    data.SetName("registry-data")
    check(gDiffractionDataSingleCrystalRegistry, data)
    check(gRefinableObjRegistry, data)
    check(gTopRefinableObjRegistry, data)


def test_powder_pattern_sub_objects(crystal):
    pattern = PowderPattern()
    pattern.SetName("registry-pattern")
    pattern.SetWavelength(1.5)
    pattern.SetPowderPatternPar(0.1, 0.01, 100)
    pattern.SetMaxSinThetaOvLambda(0.2)
    diffraction = pattern.AddPowderPatternDiffraction(crystal)
    diffraction.SetName("registry-diffraction")
    background = pattern.AddPowderPatternBackground()
    background.SetName("registry-background")
    check(gPowderPatternRegistry, pattern)
    check(pattern.GetSubObjRegistry(), diffraction)
    check(pattern.GetSubObjRegistry(), background)
    names = [o.GetClassName() for o in diffraction.GetSubObjRegistry()]
    assert "TextureMarchDollase" in names


def test_optimization_registry(crystal):
    mc = MonteCarlo("registry-mc")
    objs = [
        gOptimizationObjRegistry.GetObj(
            gOptimizationObjRegistry.Find("registry-mc")
        ),
        gOptimizationObjRegistry[gOptimizationObjRegistry.Find("registry-mc")],
        *[o for o in gOptimizationObjRegistry if o.GetName() == mc.GetName()],
    ]
    assert len(objs) == 3
    assert all(o is mc for o in objs)


def test_index_out_of_range(crystal):
    registry = crystal.GetScatteringPowerRegistry()
    with pytest.raises(Exception, match="i >= nb"):
        registry.GetObj(len(registry))


def test_registry_object_keeps_crystal_alive(loadcifdata):
    """The object can be used once the crystal is no longer
    referenced."""
    sp = loadcifdata("paracetamol.cif").GetScatteringPowerRegistry()[0]
    assert sp.GetName()
    assert sp.GetBiso() > 0


def test_load_xml_single_crystal_data(crystal, tmp_path):
    """Loaded objects are returned from gTopRefinableObjRegistry."""
    data = DiffractionDataSingleCrystal(crystal)
    data.SetName("registry-data-xml")
    data.GenHKLFullSpace2(0.3, True)
    data.SetIobsToIcalc()
    path = str(tmp_path / "registry.xml")
    xml_cryst_file_save_global(path)
    loaded = xml_cryst_file_load_all_object(path)
    found = [o for o in loaded if o.GetName() == "registry-data-xml"]
    assert len(found) == 1
    assert type(found[0]) is DiffractionDataSingleCrystal
    assert found[0].GetNbRefl() == data.GetNbRefl()
    assert found[0].GetCrystal().GetName() == crystal.GetName()
