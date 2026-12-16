# -*- coding: utf-8 -*-

import importlib.metadata


try:
    __version__ = importlib.metadata.version("cortical_tiles")
except importlib.metadata.PackageNotFoundError:
    __version__ = None

version_list = __version__.split('.')
version_num = [int(x) for x in version_list[:3]]
version_major, version_minor, version_micro = version_num
version_extra = '' if len(version_list) < 4 else version_list[3]

CLASSIFIERS = ['Development Status :: 5 - Production/Stable',
               'Environment :: Console',
               'Intended Audience :: Developers',
               'Intended Audience :: Science/Research',
               'Intended Audience :: Education',
               'Operating System :: OS Independent',
               'Programming Language :: Python',
               'Topic :: Scientific/Engineering',
               'Topic :: Utilities',
               'Topic :: Software Development :: Libraries']


description = 'Deep learning utilities to characterize sulcus patterns'

# versions for dependencies
SPHINX_MIN_VERSION = '1.0'

# Main setup parameters
NAME = 'cortical_tiles'
PROJECT = 'cortical_tiles'
ORGANISATION = "neurospin"
MAINTAINER = "nobody"
MAINTAINER_EMAIL = "support@neurospin.info"
DESCRIPTION = description
URL = "https://github.com/neurospin/cortical_tiles"
DOWNLOAD_URL = "https://github.com/neurospin/cortical_tiles"
LICENSE = "CeCILL license version 2"
AUTHOR = "Louise Guillon, Pierre Auriau, Aymeric Gaudin and Joel Chavas"
AUTHOR_EMAIL = ""
PLATFORMS = "OS Independent"
PROVIDES = ["cortical_tiles"]
REQUIRES = ['six',
            'numpy>=1.17.3,<1.27.0',
            'pytest',
            'GitPython',
            'typing',
            'joblib',
            'tqdm>=4.36',
            'pqdm',
            'p_tqdm',
            'scikit-image',
            'etelemetry==0.3.1',
            'dico_toolbox @ \
                git+https://git@github.com/neurospin/dico_toolbox#egg=dico_toolbox',
            'colorado @ \
                git+https://git@github.com/neurospin/colorado#egg=colorado',
            'point-cloud-pattern-mining @ \
                git+https://git@github.com/neurospin/point-cloud-pattern-mining@main#egg=point-cloud-pattern-mining']
EXTRA_REQUIRES = {
    "plotting": ["matplotlib", "seaborn"],
    "doc": ["sphinx>=" + SPHINX_MIN_VERSION, 'sphinx-rtd-theme']}

brainvisa_build_model = 'pure_python'
