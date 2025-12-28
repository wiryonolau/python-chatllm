import sys

from setuptools import setup

if sys.version_info < (3,13):
    raise RuntimeError("requires Python 3.13+")

setup()