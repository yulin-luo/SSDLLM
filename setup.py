from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).parent

with open(ROOT / "requirements.txt", encoding="utf-8") as f:
    required = [
        line.strip()
        for line in f
        if line.strip() and not line.lstrip().startswith("#")
    ]

with open(ROOT / "README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="ssdllm",
    version="0.1.0",
    author="Yulin Luo, Ruichuan An, Bocheng Zou, Yiming Tang, Jiaming Liu, Shanghang Zhang",
    author_email="",
    description="SSD-LLM: Subpopulation Structure Discovery with Large Language Models (ECCV 2024)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yulin-luo/SSDLLM",
    py_modules=["utils"],
    packages=find_packages(exclude=("tests", "tests.*")),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=required,
    include_package_data=True,
)
