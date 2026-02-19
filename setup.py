"""Setup script for FinVerse CFA Level 1 Adapter."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="finverse-cfa-adapter",
    version="1.0.0",
    author="FinVerse Research Team",
    description="CFA Level 1 Domain Adapter for FinVerse Agent System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/finverse-cfa-adapter",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "datasets>=2.14.0",
        "peft>=0.8.0",
        "trl>=0.7.0",
        "bitsandbytes>=0.41.0",
        "nltk>=3.8.0",
        "scikit-learn>=1.3.0",
        "rouge-score>=0.1.2",
        "openpyxl>=3.1.0",
        "tqdm>=4.66.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "finverse-train=scripts.train:main",
            "finverse-eval=scripts.evaluate:main",
            "finverse-infer=scripts.inference:main",
        ],
    },
)
