from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

setup(
    name="basketball-analysis-ai",
    version="2.0.0",
    author="Basketball Analysis AI Team",
    author_email="info@basketballanalysis.ai",
    description="Advanced NBA analytics platform with machine learning predictions",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/basketball-analysis-ai",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Sports Analysts",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=0.990",
        ],
        "docs": [
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "basketball-ai=app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "basketball_analysis_ai": [
            "data/*.csv",
            "data/*.json",
            "models/trained/*.pkl",
            "static/css/*.css",
            "static/images/*",
        ],
    },
    keywords=[
        "basketball",
        "nba",
        "analytics",
        "machine-learning",
        "sports-analytics",
        "data-science",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/basketball-analysis-ai/issues",
        "Source": "https://github.com/yourusername/basketball-analysis-ai",
        "Documentation": "https://basketball-analysis-ai.readthedocs.io/",
    },
)