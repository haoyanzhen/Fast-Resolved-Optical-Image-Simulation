from pathlib import Path

from setuptools import setup, find_packages

metadata = {}
exec(Path("src/frois/_version.py").read_text(), metadata)

setup(
    name="frois",
    version=metadata["__version__"],
    description="fast resolved optical image simulation",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Hao Yan-Zhen",
    author_email="haoyanzhen@shao.ac.cn",
    url="https://github.com/haoyanzhen/Fast-Resolved-Optical-Image-Simulation",
    license="MIT",

    packages=find_packages(where="src"),
    package_data={"frois.integrators": ["gaussian.cu"]},
    package_dir={"": "src"},

    python_requires=">=3.8",

    install_requires = [
        "astropy",
        "h5py",
        "numpy",
        "pandas",
        "scipy",
        "torch>=1.11",
    ],

    extras_require={"plots": ["matplotlib"]},

    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
