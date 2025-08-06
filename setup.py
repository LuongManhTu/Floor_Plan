from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = f.read().splitlines()

setup(
    name="floorplan_analyzer",
    version="1.0.0",
    author="ANLab",
    author_email="example@example.com",
    description="A tool for analyzing and segmenting floor plan images",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/floorplan-analyzer",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "floorplan-analyze=floorplan_analyzer.main:main",
            "floorplan-train=floorplan_analyzer.train:main",
            "floorplan-prepare=floorplan_analyzer.data.prepare_dataset:main",
        ],
    },
) 