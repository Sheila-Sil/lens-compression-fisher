"""lenscomp: how much strong-lensing substructure information survives lossy compression.

Modules
-------
cosmology      flat LCDM distances, truncated-SIS subhalo mass
lens           SIE + shear lens simulator with supersampled ray tracing and PSF
detection      15-parameter Jacobian, marginalised signal s_perp, matched filter T
codecs/        dithered quantization + Rice, JPEG-2000, learned hyperprior codec
training_data  randomised training stamps for the learned codec
experiment     R_F and null bias beta with paired noise and bootstrap errors
analysis       detection floor M_min and Tables 0-3
figures        Figures 1-4
"""

__version__ = "1.0.0"
