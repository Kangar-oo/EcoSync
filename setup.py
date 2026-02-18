from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="echosync",
    version="1.0.0",
    author="EchoSync Team",
    author_email="echosync@example.com",
    description="Real-time ISL to Speech Translation Framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/echosync/echosync",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
            "sphinx>=6.0.0",
            "sphinx-rtd-theme>=1.2.0",
        ],
        "gpu": [
            "tensorrt>=8.6.0",
        ],
        "audio": [
            "sounddevice>=0.4.0",
            "pyaudio>=0.2.11",
        ],
    },
    entry_points={
        "console_scripts": [
            "echosync-demo=scripts.demo:main",
            "echosync-train=scripts.train:main",
            "echosync-evaluate=scripts.evaluate:main",
        ],
    },
    include_package_data=True,
    package_data={
        "echosync": [
            "data/models/*",
            "config/*.yaml",
        ],
    },
    zip_safe=False,
)
