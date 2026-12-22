# Data availability

No observational data were used. All lens images, training sets and compressed products
are simulated and can be regenerated from fixed random seeds.

* **Code:** this repository, BSD 3-Clause licence.
* **Paper results:** `scripts/reproduce.sh` regenerates every table and figure in about
  3.5 hours on a four-core CPU. No GPU is required.
* **Pilot results:** `python -m lenscomp pilot`; summary tables are in `docs/`.
* **Software:** JPEG-2000 compression uses OpenJPEG 2.5.4 through Pillow; the learned
  codecs use JAX. Versions are listed in `environment.yml`.

The code and data products do not have an archive DOI yet. One will be added here when a
release is archived.
