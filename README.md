# Project
Studies the ground-state and low-energy excitations of a Bose-Hubbard Harper-Hofstadter quantum many-body problem, in the presence of long-range anisotropic interactions along one direction. The system is assumed to be periodic in both directions. The code exploits the magnetic translation symmetry.

Can extract 
(1) Density 
(2) Density-density correlation functions
(3) The Green function
(4) The correlation functions in momentum space
(5) The expectation value of the projector onto the lowest band
(6) The particle entanglement spectrum

## Building

Build the project 

mkdir build 
cd build 
cmake .. 
make 


and run it with ./lattice_fqh 

Simulation results are written to: ./output

NB: The code uses [PETSC](https://petsc.org/release/) and [SLEPC](https://slepc.upv.es/release/) libraries. The CMAKE file needs to be modified according to the installation location.

## Usage

An example of the usage is given in main.cpp
