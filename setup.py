from setuptools import find_namespace_packages, setup

with open("requirements.txt") as f:
    reqs = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]

# Optional parts, pinned per docs/reviews/2026-12-09-dependency-audit.md.
# `gui`: the browser GUI's server (falknerephys/gui). Without it the install is headless: the
# library and CLI work in full and only `falknerephys -gui` is unavailable. The lab env
# (environment.yml) installs it.
extras = {
    "analysis": ["pynapple==0.11.4"],
    "gui": ["fastapi>=0.115", "uvicorn>=0.30"],
}
extras["all"] = sorted({r for group in extras.values() for r in group})

setup(
    name="falknerephys",
    version="0.0.1",
    description="Analyses code for Falkner Lab silicon probe recordings",
    url="https://github.com/FalknerLab/FalknerEphys.git",
    author="David Allen, Nancy Mack, Bartul Mimica, Stefan N Oline",
    author_email="falknermice@gmail.com",
    packages=find_namespace_packages(),
    include_package_data=True,
    entry_points={"console_scripts": ["falknerephys=falknerephys.cli:main",]},
    python_requires=">=3.12,<3.13",
    install_requires=reqs,
    extras_require=extras,
    license_files=("LICENCE",),
    license="BSD-3 Licence")
