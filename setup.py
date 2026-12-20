import re
from pathlib import Path
from setuptools import setup, find_packages


ROOT = Path(__file__).parent.resolve()


def read_long_description() -> str:
	for name in ("README.md", "readme.md"):
		readme = ROOT / name
		if readme.is_file():
			return readme.read_text(encoding="utf-8")
	return "MTinv_OT: Magnetotelluric 1D and 2D modeling and inversion toolbox."


def read_version() -> str:
	"""Read __version__ from src/mt1d_inv/__init__.py without importing (avoids exec side effects)."""
	init_path = ROOT / "src" / "mt1d_inv" / "__init__.py"
	if init_path.is_file():
		text = init_path.read_text(encoding="utf-8")
		m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
		if m:
			return m.group(1)
	return "0.0.0"


setup(
	name="mtinv-ot",
	version=read_version(),
	description="1D and 2D magnetotelluric modeling and inversion with optimal transport.",
	long_description=read_long_description(),
	long_description_content_type="text/markdown",
	author="Xinran Liu, Xuanzhang Chen, Bo Yang, Ziyu Tang",
	author_email="xinran.liu@zju.edu.cn",
	url="https://github.com/MTinv-OT/MTinv_OT",
	license="MIT",
	python_requires=">=3.10",
	package_dir={"": "src"},
	packages=find_packages("src"),
	include_package_data=True,
	install_requires=[
		"numpy",
		"matplotlib",
		"scikit-image",
		"pandas",
		"scipy",
		"geomloss>=0.2.6",
		"torch",
	],
	extras_require={
		# Preserve pip install ".[ot]" for existing notebooks.
		"ot": [],
		"dev": [
			"jupyter",
			"pytest",
		],
	},
	classifiers=[
		"Programming Language :: Python :: 3",
		"Programming Language :: Python :: 3 :: Only",
		"Intended Audience :: Science/Research",
		"License :: OSI Approved :: MIT License",
		"Topic :: Scientific/Engineering :: Physics",
		"Topic :: Scientific/Engineering :: Information Analysis",
	],
)
