from setuptools import setup, find_packages

setup(
    name='crowdedfield',
    version='0.0',
    description='Setting up crowded field analyse code',
    author='Haoyanzhen',
    author_email='haoyanzhen@shao.ac.cn',
    url='',
    packages=find_packages(include=['simulation']),
    install_requires=[
        'astropy>=5.1.1',
        'numpy>=1.23.5',
        'pandas>=1.5.1',
        'scipy>=1.11.3',
        'torch>=2.1.2',
    ],
    setup_requires=['pytest-runner', 'flake8'],
    package_data={'simulation': ['simulation/data/gaussian_fitting/*']}
)