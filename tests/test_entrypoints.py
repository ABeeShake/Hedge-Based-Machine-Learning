"""Entry-point checks: every pipeline module imports, and every `python -m <module>` call in the Makefile,
run_on_vm.sh, the SLURM jobs and the helper scripts names a module that exists.

Run:   python3 tests/test_entrypoints.py
"""
import glob
import importlib
import importlib.util
import os
import pkgutil
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PACKAGES = ("data_prep", "simulation", "analysis", "manuscript")
CALL = re.compile(r"-m ((?:data_prep|simulation|analysis|manuscript)(?:\.\w+)+)(?: (\w+))?")


def modules():
    for pkg in PACKAGES:
        mod = importlib.import_module(pkg)
        for info in pkgutil.walk_packages(mod.__path__, prefix=pkg + "."):
            if not info.name.endswith("__main__"):
                yield info.name


def test_all_modules_import():
    names = list(modules())
    assert len(names) >= 40, len(names)
    for name in names:
        mod = importlib.import_module(name)
        for attr in ("BASE_DIR", "BASE"):  # a module that defines its repository root must point at the real one
            if isinstance(getattr(mod, attr, None), str):
                assert os.path.samefile(getattr(mod, attr), ROOT), f"{name}.{attr} = {getattr(mod, attr)}"


def test_every_module_call_resolves():
    files = ["Makefile", "run_on_vm.sh"] + glob.glob("slurm/*") + glob.glob("scripts/*.sh") + glob.glob("tools/*.py")
    n = 0
    for rel in files:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            text = fh.read()
        for mod, sub in CALL.findall(text):
            spec = importlib.util.find_spec(mod)
            assert spec is not None, f"{rel}: python -m {mod} does not exist"
            if spec.submodule_search_locations:  # a package: needs __main__ and a known subcommand
                main = importlib.util.find_spec(mod + ".__main__")
                assert main is not None, f"{rel}: package {mod} has no __main__"
                names = importlib.import_module(mod + ".__init__").__doc__ or ""
                assert sub and sub in names, f"{rel}: python -m {mod} {sub!r} is not a subcommand"
            n += 1
    assert n >= 60, n


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
