cmake_minimum_required(VERSION 3.1)

# Project name
project(lattice_fqh CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Sources
set(SOURCES
    ./main.cpp
    ./modules/basis.cpp
    ./modules/lattice.cpp
)


find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED )

# Add the directories for PETSc headers and libraries
include_directories(/home/alberto/petsc_complex/include)
link_directories(/home/alberto/petsc_complex/lib)

# Add the directories for SLEPc headers and libraries
include_directories(/home/alberto/slepc_complex/include)
link_directories(/home/alberto/slepc_complex/lib)

# Add the executable
add_executable(lattice_fqh ${SOURCES})

# Set compiler options for the target
target_compile_options(lattice_fqh PRIVATE ${OpenMP_C_FLAGS} -O3 -fconcepts -fopenmp -mavx)

# Link the necessary libraries for the target

target_link_libraries(lattice_fqh PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(lattice_fqh PRIVATE Boost::boost)
target_link_libraries(lattice_fqh PRIVATE ${OpenMP_EXE_LINKER_FLAGS} -lgsl -lopenblas -llapack -lgomp -lboost_iostreams -lboost_system -lboost_filesystem -lm -lcuda -ldl -fopenmp -lpetsc -lslepc -lfftw3)
