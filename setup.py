import os
import setuptools

this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setuptools.setup(
    name="deepnps",
    # The source bundle distributed with the manuscript may not include Git
    # metadata.  Keep editable/local installs reproducible in that case.
    use_scm_version={"fallback_version": "0.5.0.dev0"},
    license="MIT",
    author="Krzysztof Maziarz",
    author_email="krzysztof.maziarz@microsoft.com",
    description="DeepNPS molecular generation and prediction framework.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    setup_requires=["setuptools_scm"],
    python_requires=">=3.7",
    install_requires=[
        "dpu-utils>=0.2.13",
        "more-itertools",
        # TensorFlow 2.9 wheels use the NumPy 1.x C API.
        "numpy>=1.19.2,<1.24",
        "protobuf<4.21",  # Avoid the breaking 4.21.0 release.
        "scikit-learn>=0.24.1",
        "tensorflow>=2.1,<2.10",  # Avoid versions 2.10+ which suffer from memory leaks.
        "tf2_gnn>=2.13.0",
    ],
    packages=setuptools.find_packages(),
    package_data={"": ["test_datasets/*.pkl.gz", "test_datasets/*.smiles"]},
    include_package_data=True,
    entry_points={"console_scripts": ["deepnps=deepnps.cli.cli:main"]},
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
