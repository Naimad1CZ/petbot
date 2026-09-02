from pathlib import Path
from setuptools import find_packages, setup


project_root = Path(__file__).parent
install_requires = [
    "gevent-websocket>=0.10.1",
    "simple-websocket==1.0.0",
    "flask==2.2.5",
    "requests",
    "coloredlogs",
    "pyyaml",
    "ddgs",
    "click",
]

setup(
    name="petbot",
    version="1.0.0",
    python_requires=">=3.8",
    description="petbot ai: tireless informative companion.",
    author="Damian Waloszek, Ondrej Platek, Ondrej Dusek",
    author_email="DWaloszek@seznam.cz",
    long_description=(project_root / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/Naimad1CZ/petbot",
    license="Apache-2.0 License",
    packages=find_packages(exclude=["test", "test.*"]),
    # package_dir={"": "src"},
    package_data={
        "petbot": ["static/css/*", "static/img/*", "static/js/*", "templates/*"],
    },
    data_files=[("petbot", ["petbot/config.yml"])],
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "petbot=petbot.bin.serve:run",
        ],
    },
    install_requires=install_requires,
    extras_require={
        "dev": [
            "wheel",
            "black",
            "ipdb",
        ],
        "deploy": [
            "gunicorn>=20.1.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Intended Audience :: Science/Research",
        "Operating System :: POSIX :: Linux",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Typing :: Typed",
    ],
)
