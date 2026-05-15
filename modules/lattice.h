#ifndef LATTICE_H
#define LATTICE_H

#include <slepceps.h>
#include <petsc.h>
#include <petscmat.h>


#include "basis.h"

namespace lattice {
	struct eigenproblem{
		std::vector<Eigen::VectorXd> energyEigenvalues;
		std::vector<Eigen::MatrixXcd> eigenVectors;
	};

	class torus{
		private:
			// Progress bar
			void progress_bar(double percentage);

			// Parameters
			int N;
			int maxParticlesPerSite;
			int nx, ny, squareDimension;
			int symmetry_sectors, magnetic_translation, p;
						
			// Eigenvalues of the magnetic translations. Fix the Hilbert space sector
			int tx_eigenvalue, ty_eigenvalue;
			double kx, ky;
			int symmetrySector;
			
			std::vector<std::vector<int>> statesInSector;
			std::vector<std::vector<int>> map;

			// Number of eigenvalues for the many-body problem
			int numberOfEigenvalues;

			// Eigenstuff
			std::vector<uint> nonzeroElementsPerRow;

			Eigen::VectorXd eigenvalues;
			Eigen::MatrixXcd eigenvectors;

			void HConstruct(Mat *A);
			Eigen::VectorXd diagonalize();

			// System parameters
			double Jx, Jy;
			double alpha;

			double twist_angle_x;
			double twist_angle_y;

			double Uinteraction;
			double Uanisotropy_X, Uanisotropy_Y;

			// Basis
			basis::basis fockSpace;

			// Single particle orbitals

			bool lpb = false;
			Eigen::Tensor<std::complex<double>, 4> lowestSingleParticleBand;

			bool wo = false;
			Eigen::Tensor<std::complex<double>, 3> lowestSingleParticleBand_WannierOrbitals;
			void singleParticleOrbitalsCompute();

			// Routines for the Hamiltonian diagonalization
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> hoppingHamiltonianConstruct();
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> interactionHamiltonianConstruct();

			// Routines for the entanglement spectrum computation
			std::vector<std::pair<std::vector<int>, std::vector<int>>> fockBipartititonGenerate(const std::vector<int> &v, int NA, basis::basis &basisA);			
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> reducedDensityMatrixConstruct(int NA, std::pair<int,int> momentum_sector, const std::vector<Eigen::VectorXcd> &ground_states, std::vector<std::pair<int, int>> &ground_state_momentum_sectors);

			void convertEigenMatrixToPetsc( Mat *PetscMat, Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> &EigenMat );

		public:		
			// Diagonalization of the single particle Hamiltonian
			Eigen::VectorXd singleDiagonalization(std::pair<int,int> magneticTranslationsEigenvalues, double x_hopping, double y_hopping, double theta_x, double theta_y, double interactionScale, double anisotropyScale_x, double anisotropyScale_y);

			// Particle entanglement spectrum computation
			Eigen::VectorXd particleEntanglementSpectrum(int NA, std::pair<int,int> momentum_sector, const std::vector<Eigen::VectorXcd> &ground_states, std::vector<std::pair<int, int>> &ground_state_momentum_sectors, int n_ev);
			
			// Compute observables
			eigenproblem results;

			Eigen::MatrixXd density_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector );
			Eigen::MatrixXd densityDensityCorrelationFunction_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector );
			Eigen::MatrixXcd twoPointGreenFunction_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector );

			double lowestBandProjector( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector );
			Eigen::MatrixXcd fourPointGreenFunction_momentumSpace_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector );

			Eigen::Tensor<std::complex<double>, 3> get_lowestSingleParticleBand_WannierOrbitals();
			Eigen::Tensor<std::complex<double>, 4> get_lowestSingleParticleBand();

			// Class declaration
			torus(int numberOfParticles, int Nx, int Ny, int p, int q, int maxNumberOfParticlesPerSite, int n_evals);
			~torus();
	};

}

#endif
