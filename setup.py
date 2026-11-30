from setuptools import setup, find_packages

setup(
    name="pavoids",
    version="0.1.0",
    description="A system-agnostic toolkit for diagnosing and modeling non-negativity-induced voids in photoacoustic tomography",
    author="Anirudh R",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn"
    ],
    python_requires=">=3.8",
)
