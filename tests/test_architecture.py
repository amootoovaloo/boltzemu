"""Which parts of boltzemu may import which (read from the source with ast), so that the structure holds:

    the CCL port (jaxccl) never imports the emulators: it builds on Cosmology and the backends
    Cosmology and the backends never import the CCL port (it sits on top of them)
    emulator.core imports no kind of emulator, nor the public api or the command line
    a kind of emulator imports no other kind (each is self-contained; the backends it needs are allowed)
    the backends use an emulator kind only through its storage and evaluation module (network.py)
"""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "boltzemu"
KINDS = ("transfer", "growth", "power")


def imports(path):
    """The absolute boltzemu modules a file imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("boltzemu"):
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names if alias.name.startswith("boltzemu"))
    return found


def modules(folder):
    return {path: imports(path) for path in (PACKAGE / folder).rglob("*.py")}


def offending(folder, forbidden):
    """{file: imports} of the files in folder that import a module starting with any of forbidden."""
    return {str(path.relative_to(PACKAGE)): sorted(name for name in names if name.startswith(forbidden))
            for path, names in modules(folder).items() if any(name.startswith(forbidden) for name in names)}


def test_the_ccl_port_does_not_import_the_emulators():
    assert offending("jaxccl", ("boltzemu.emulator",)) == {}


def test_cosmology_and_backends_do_not_import_the_ccl_port():
    assert offending("backends", ("boltzemu.jaxccl",)) == {}
    assert not any(name.startswith("boltzemu.jaxccl") for name in imports(PACKAGE / "cosmology.py"))


def test_emulator_core_imports_no_kind():
    forbidden = tuple(f"boltzemu.emulator.{kind}" for kind in KINDS) + ("boltzemu.emulator.api",
                                                                        "boltzemu.emulator.cli")
    assert offending("emulator/core", forbidden) == {}


def test_a_kind_imports_no_other_kind():
    for kind in KINDS:
        others = tuple(f"boltzemu.emulator.{other}" for other in KINDS if other != kind)
        assert offending(f"emulator/{kind}", others) == {}, kind


def test_backends_use_emulators_through_their_network_modules():
    allowed = ("boltzemu.emulator.core",) + tuple(f"boltzemu.emulator.{kind}.network" for kind in KINDS)
    for path, names in modules("backends").items():
        emulator_imports = {name for name in names if name.startswith("boltzemu.emulator")}
        unexpected = {name for name in emulator_imports if not name.startswith(allowed)
                      and name not in ("boltzemu.emulator.growth", "boltzemu.emulator.transfer")}
        assert not unexpected, (str(path.relative_to(PACKAGE)), sorted(unexpected))
