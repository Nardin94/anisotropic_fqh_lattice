#include <iostream>
#include <vector>
#include <complex>

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <Eigen/SparseCore>
#include <unsupported/Eigen/CXX11/Tensor>

#include <boost/math/special_functions/binomial.hpp>

#include <chrono>
#include <unordered_set>

#include <slepceps.h>
#include <petsc.h>
#include <petscmat.h>

#include "lattice.h"
#include "basis.h"

using namespace std::complex_literals;

namespace lattice{
	typedef Eigen::Triplet<std::complex<double>> T;
	
	// Members of the lattice::torus class
		// Progress bar
		void torus::progress_bar(double percentage){  
			int barWidth = 50;

			printf("\t\t[");
			int pos = int(barWidth * percentage / 100. + 0.1);
			for (int i = 0; i < barWidth; ++i) {
				if (i <= pos) printf("=");
				else printf(" ");
			}
			printf("]  ≈ %.0lf %%\r", percentage);
			
			return;
		}	

		// Single particle orbitals
		void torus::singleParticleOrbitalsCompute(){

			lpb = true;

			// To get out the single particle wavefunctions we numerically solve Harper's equation
			// |kx, ky> = sum_{xy} e^{i kx x/q} e^{i ky y} u_n(x)
			// -Jx (exp(-i kx/q) u_n(x-1) + exp(i kx/q) u_n(x+1)) - 2Jy cos(2pi p/q x - ky) u_n(x)
			
			lowestSingleParticleBand.resize(nx/magnetic_translation, ny, nx, ny);

			// 1.0 Fix the momentum sector
			for(uint tx=0; tx<nx/magnetic_translation; tx++){

				for(uint ty=0; ty<ny; ty++){
					double qx = 2.*M_PI / (nx/magnetic_translation) * tx;
					double qy = 2.*M_PI / (ny) * ty;

					// 1.1 Define the Hamiltonian and fill its matrix elements
					Eigen::MatrixXcd harper_hamiltonian(magnetic_translation, magnetic_translation);
					harper_hamiltonian.setZero();

					for(int x_site=0; x_site<magnetic_translation; x_site++){
						// Lower triangle
						harper_hamiltonian(x_site, (x_site-1+magnetic_translation)%magnetic_translation) = - Jx * std::exp(-1.i * qx/magnetic_translation);
						
						// Diagonal
						harper_hamiltonian(x_site, x_site) = -2. * Jy * std::cos(2.*M_PI*alpha*x_site - qy);

						// Upper triangle
						harper_hamiltonian(x_site, (x_site+1)%magnetic_translation) = - Jx * std::exp(+1.i * qx/magnetic_translation);
					}

					// 1.3 Diagonalize it
					Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(harper_hamiltonian);

					if(solver.info() != Eigen::Success){
						std::cerr << "Harper Hamiltonian eigenvalue decomposition failed\n";
						exit(1);
					}

					// Save the wavefunctions
					Eigen::VectorXcd evec = solver.eigenvectors().col(0);
					//std::cout << "\n" << tx << " " << ty << "\n";
					//std::cout << solver.eigenvalues();


					for(uint x=0; x<nx; x++){
						for(uint y=0; y<ny; y++){
							lowestSingleParticleBand(tx, ty, x, y) = std::exp(1i * (qx*x/magnetic_translation+qy*y)) * evec(x%magnetic_translation) / std::sqrt(nx*ny/magnetic_translation);
						}
					}
					
				}
			}

			// 2.0 Choose a gauge
			for(uint tx=0; tx<nx/magnetic_translation; tx++){
				for(uint ty=0; ty<ny; ty++){
					
					std::complex<double> phase;
					if( std::abs(lowestSingleParticleBand(tx,ty,ty%magnetic_translation,0)) > 1.e-8 ){
						phase = std::conj( lowestSingleParticleBand(tx,ty,ty%magnetic_translation,0) ) / std::abs( lowestSingleParticleBand(tx,ty,ty%magnetic_translation,0) );
					}
					else{
						std::cout << "Cannot fix the gauge!\n";
						exit(1);
					}

					for(int x_site=0; x_site<nx; x_site++){
						for(int y_site=0; y_site<ny; y_site++){
							lowestSingleParticleBand(tx,ty,x_site,y_site) *= phase;
						}
					}
				}
			}

			// 3.0 Compute the Wannier orbitals
			if( p == 1 and 2*N == nx and p*ny == magnetic_translation ){
				wo = true;

				// Build a set of Wannier "Landau-like" orbitals
				lowestSingleParticleBand_WannierOrbitals.resize(nx*ny/magnetic_translation, nx, ny);

				for(uint X=0; X<nx/magnetic_translation; X++){
					for(uint ty=0; ty<ny; ty++){					
						Eigen::MatrixXcd tmp(nx, ny);
						tmp.setZero();

						for(uint x=0; x<nx; x++){
							for(uint y=0; y<ny; y++){

								for(uint tx=0; tx<nx/magnetic_translation; tx++){
									double qx = 2.*M_PI / (nx/magnetic_translation) * tx;
									tmp(x, y) += lowestSingleParticleBand(tx,ty,x,y) * std::exp(1.i * qx * X ) / std::sqrt(nx/magnetic_translation);
								}
							}
						}

						uint max_index = 0;
						for(uint index=1; index<nx; index++){
							if( std::abs(tmp(index,0)) > std::abs(tmp(max_index,0)) ){
								max_index = index;
							}
						}

						for(uint x=0; x<nx; x++){
							for(uint y=0; y<ny; y++){
								lowestSingleParticleBand_WannierOrbitals(max_index, x, y) = tmp(x, y);
							}
						}

						double normalization = 0;
						for(uint x=0; x<nx; x++){
							for(uint y=0; y<ny; y++){
								normalization += std::norm(tmp(x, y));
							}
						}
						if( std::abs(normalization - 1) > 1.e-6 ){
							std::cout << "The Wannier orbital is not normalized!!\n";
							std::cout << "Norm = " << normalization << "\n\n";
							exit(1);
						}

					}
				}

				/*
				for(uint m=0; m<nx*ny/magnetic_translation; m++){
					printf("Orbital m=%d\n", m);

					for(uint x=0; x<nx; x++){
						for(uint y=0; y<ny; y++){
							std::complex<double> z = lowestSingleParticleBand_WannierOrbitals(m, x, y);
							std::cout << x << "\t" << y << "\t" << std::real(z) << "\t" << std::imag(z) << "\n";
						}
					}

					std::cout << "\n\n";
				}
				//*/
			}

			return;
		}

		// Construction of the hopping Hamiltonian		
		Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> torus::hoppingHamiltonianConstruct(){			
			// Generate the hopping matrix elements
			std::vector<T> list{};
			list.reserve( 4*N*fockSpace.symmetry_connected_focks.size() );
			
			int percentage = 0, new_percentage;
						
			for( uint initialState = 0; initialState<statesInSector[symmetrySector].size(); initialState++ ){
				new_percentage = (int)((double)(initialState) / statesInSector[symmetrySector].size() * 100);
				if( new_percentage != percentage ){
					percentage = new_percentage;
					//progress_bar( percentage );
				}
				
				// Fix an initial state within the symmetry sector (the reference state)
				int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ][0];
				
				// Make a copy of the reference vector
				std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];

				// Copy the particle positions to a non-sparse configuration vector
				std::vector<int> extendedConfiguration( squareDimension, 0 );
				for(auto site : configuration){
					extendedConfiguration[site] += 1;
				}

				// I should not hop twice from the same site (when it is doubly occupied)
				std::unordered_set<double> seenElements;

				// Loop over all the non-doubly-occupied sites
				for(auto oldPosition : configuration){
					
					// Check whether I already hopped from this site
					if(seenElements.find( oldPosition ) == seenElements.end()){
						seenElements.insert( oldPosition );

						std::pair<int,int> xy = fockSpace.array2lattice(oldPosition);
						int x = xy.first;
						int y = xy.second;

						// Hop along +x
						if(x+1 < nx){
							// Compute new position
							int newPosition = fockSpace.lattice2array(x+1, y);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jx * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];	
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						if(x+1 == nx){
							// Compute new position
							int newPosition = fockSpace.lattice2array(0, y);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jx * std::exp( 1i * twist_angle_x ) * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						// Hop along -x
						if(x > 0){
							// Compute new position
							int newPosition = fockSpace.lattice2array(x-1, y);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jx * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						if(x == 0){
							// Compute new position
							int newPosition = fockSpace.lattice2array(nx-1, y);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jx * std::exp( - 1i * twist_angle_x ) * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						// Hop along y
						if(y+1 < ny){
							// Compute new position
							int newPosition = fockSpace.lattice2array(x, y+1);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jy * std::exp( 1i * ( 2. * M_PI * alpha * x ) ) * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						if(y+1 == ny){
							// Compute new position
							int newPosition = fockSpace.lattice2array(x, 0);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jy * std::exp( 1i * twist_angle_y ) * std::exp( 1i * ( 2. * M_PI * alpha * x ) ) * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						// Hop along -y
						if(y > 0){
							// Compute new position
							int newPosition = fockSpace.lattice2array(x, y-1);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jy * std::exp( - 1i * ( 2. * M_PI * alpha * x ) ) * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}

						if(y == 0){
							// Compute new position
							int newPosition = fockSpace.lattice2array(x, ny-1);

							// Check wether I can create a new particle at the new site
							if( extendedConfiguration[newPosition] < maxParticlesPerSite ){
								// Compute the matrix element
								std::complex<double> matrixElement = - Jy * std::exp( - 1i * twist_angle_y ) * std::exp( - 1i * ( 2. * M_PI * alpha * x ) ) * std::sqrt( (double)(extendedConfiguration[oldPosition] * (extendedConfiguration[newPosition] + 1)) );

								// Move the partice
								extendedConfiguration[oldPosition] -= 1;
								extendedConfiguration[newPosition] += 1;

								// Compute the tag, and look it up
								double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
								int state = fockSpace.tagSearch( hash );
								int state_group = fockSpace.symmetryGroup[ state ];								
								int finalState = map[symmetrySector][ state_group ];
								
								if( finalState != -1 ){
									// Compute the phase associated to the symmetry sector
									int x_translations_number = fockSpace.distanceFromReference[state].first;
									int y_translations_number = fockSpace.distanceFromReference[state].second;
									
									double angle = kx * x_translations_number + ky * y_translations_number;
									
									matrixElement *= std::exp( - 1i * angle ) * std::sqrt( (double)fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ].size() / (double)fockSpace.symmetryGroupInverse[ state_group ].size() );

									// Push it back
									list.push_back(T(finalState, initialState, matrixElement));
									nonzeroElementsPerRow[initialState]++;
								}

								// Move the particle back
								extendedConfiguration[newPosition] -= 1;
								extendedConfiguration[oldPosition] += 1;								
							}
						}					
						
					}					
					
				}
			}
			
			// The number of non-zero matrix elements sets the matrix dimension
			Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor> Hsp(statesInSector[symmetrySector].size(), statesInSector[symmetrySector].size());
			Hsp.setFromTriplets(list.begin(), list.end());
			
			return Hsp;
		}

		// Construction of the interaction part
		Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> torus::interactionHamiltonianConstruct(){
			// Generate the hopping matrix elements
			std::vector<T> list{};
			list.reserve( statesInSector[symmetrySector].size() );

			for(uint initialState=0; initialState<statesInSector[symmetrySector].size(); initialState++){
				// Fix an initial state within the symmetry sector (the reference state)
				int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symmetrySector][initialState] ][0];
				
				// Make a copy of the reference vector
				std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];				
				
				// Copy the particle positions to a non-sparse configuration vector
				std::vector<int> extendedConfiguration( squareDimension, 0 );
				for(auto site : configuration){
					extendedConfiguration[site] += 1;
				}


				double U = 0;

				for(int site=0; site<squareDimension; site++){
					std::pair<int,int> xy = fockSpace.array2lattice( site );
					int x = xy.first;
					int y = xy.second;
									
					U += 0.5 * ( Uinteraction + Uanisotropy_X + Uanisotropy_Y ) * extendedConfiguration[site] * ( extendedConfiguration[site] - 1. );			
				}

				//*
				for(int x=0; x<nx; x++){
					for(int y1=0; y1<ny; y1++){
						int xy1 = fockSpace.lattice2array(x, y1);

						for(int y2=0; y2<y1; y2++){
							int xy2 = fockSpace.lattice2array(x, y2);
								
							U += Uanisotropy_Y * extendedConfiguration[xy1] * extendedConfiguration[xy2];
						}
					}
				}
				//*/
				//*
				for(int y=0; y<ny; y++){
					for(int x1=0; x1<nx; x1++){
						int x1y = fockSpace.lattice2array(x1, y);

						for(int x2=0; x2<x1; x2++){
							int x2y = fockSpace.lattice2array(x2, y);
								
							U += Uanisotropy_X * extendedConfiguration[x1y] * extendedConfiguration[x2y];
						}
					}
				}
				//*/				
				
				// Push back
				list.push_back( T(initialState, initialState, U) );
			}
						
			// The number of non-zero matrix elements sets the matrix dimension
			Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor> Hsp(statesInSector[symmetrySector].size(), statesInSector[symmetrySector].size());
			Hsp.setFromTriplets(list.begin(), list.end());
			
			return Hsp;
		}

		// Full diagonalization of the single particle Hamiltonian
		void torus::HConstruct(Mat *A){
			nonzeroElementsPerRow.resize( statesInSector[symmetrySector].size() ); // Initialized to 1 because I am not counting the states on the diagonal
			for(uint s=0; s<statesInSector[symmetrySector].size(); s++ ){
				nonzeroElementsPerRow[s] = 1;
			}
						
			// Construct the Hamiltonian
			std::cout << "\tConstructing the free part of the Hamiltonian...\n";
			fflush(stdout);			
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> Hfree = hoppingHamiltonianConstruct(); // This is the only off-diagonal part of the Hamiltonian. Interaction is diagonal
			std::cout << "\n\tDone. Sparsity: " << (double)Hfree.nonZeros() / (double)Hfree.size() << std::endl;
			
			std::cout << "\tConstructing the interaction part... ";
			fflush(stdout);
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> Hint = interactionHamiltonianConstruct();
			std::cout << "Done. Sparsity: " << (double)Hint.nonZeros() / (double)Hint.size() << std::endl;
			
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> H = Hfree + Hint;			

			// Converting it to a PETSc object
			std::cout << "\tConverting the " << H.rows() << "x" << H.cols() << " Hamiltonian to a PETSc object... ";
			fflush(stdout);

			PetscInt size = statesInSector[symmetrySector].size(); // Number of rows/columns
			
			PetscInt *nz; // (Expected) number of nonzeros per row
			nz = (PetscInt*)malloc(size * sizeof(PetscInt));		
		
			for(uint s=0; s<statesInSector[symmetrySector].size(); s++){		
				nz[s] = nonzeroElementsPerRow[s];
				
				if( nz[s] > size){
					nz[s] = size;
				}
			}
			
			PetscCallVoid( MatCreateSeqAIJ(PETSC_COMM_SELF, size, size, 0, nz, A) );

			for (int k = 0; k < H.outerSize(); ++k) {
				for( Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor>::InnerIterator it(H, k); it; ++it ){
					MatSetValue(*A, it.row(), it.col(), it.value(), INSERT_VALUES);
				}
			}

			MatAssemblyBegin(*A, MAT_FINAL_ASSEMBLY);
			MatAssemblyEnd(*A, MAT_FINAL_ASSEMBLY);

			free(nz);

			std::cout << "Done\n";
			
			return;
		}
		
		Eigen::VectorXd torus::diagonalize(){
			// Create a NxN PETSc matrix in sequential AIJ format and copy H to it
			PetscInt size = statesInSector[symmetrySector].size(); // Number of rows/columns
			
			Mat A;
			HConstruct(&A);

			// Diagonalize it
			std::cout << "\tDiagonalizing it... ";
			fflush(stdout);

			// Solver
			EPS eps;
			EPSCreate(PETSC_COMM_SELF, &eps);
			
			EPSSetType(eps, EPSKRYLOVSCHUR);
			EPSSetOperators(eps, A, PETSC_NULLPTR );
			EPSSetProblemType(eps, EPS_HEP);
			EPSSetWhichEigenpairs(eps, EPS_SMALLEST_REAL);
			
			int nev = numberOfEigenvalues;
			int ncv = 5 * numberOfEigenvalues;
			int mpd = ncv;
			
			if( numberOfEigenvalues > size ){
				nev = (int)(size / 2.) + 1;
			}
			if( ncv > size ){
				ncv = nev + 1;
				mpd = ncv;
			}
			
			EPSSetDimensions(eps, nev, ncv, mpd);
			
			PetscReal tol = 1e-8;
			PetscInt max_it = 5000;
			EPSSetTolerances(eps, tol, max_it);

			auto time_start = std::chrono::high_resolution_clock::now();
			
			EPSSolve(eps);
			
			auto time_end = std::chrono::high_resolution_clock::now();
					
			std::chrono::duration<double> interval = time_end - time_start;

			PetscInt iterations;
			EPSGetIterationNumber(eps, &iterations);			

			std::cout << "Done. Time taken  (solver converged after " << iterations << " iterations): " << interval.count() << " s\n";

			// Retrieve the results
			std::cout << "\tRetrieving the results... ";
			fflush(stdout);

			PetscScalar eval;
			Vec evec;
			VecCreateSeq(PETSC_COMM_SELF, statesInSector[symmetrySector].size(), &evec);

			PetscScalar *evecArray;
			evecArray = (PetscScalar*)malloc(statesInSector[symmetrySector].size() * sizeof(PetscScalar));			

			PetscInt nconv;
			EPSGetConverged(eps,&nconv);
						
			eigenvalues.resize( nconv );
			eigenvectors.resize( statesInSector[symmetrySector].size(), nconv );
			
			for(int e=0; e<nconv; e++){
				EPSGetEigenpair(eps, e, &eval, PETSC_NULLPTR, evec, PETSC_NULLPTR);
				
				eigenvalues[e] = std::real( eval );
				
				VecGetArray(evec, &evecArray);
				
				for(uint state=0; state<statesInSector[symmetrySector].size(); state++){
					eigenvectors(state, e) = evecArray[state];
				}
				
				VecRestoreArray(evec, &evecArray);
			}

			// Destroy and finalize
			free(evecArray);
			MatDestroy(&A);
			VecDestroy(&evec);
			EPSDestroy(&eps);
			
			std::cout << "Done\n";

			if( nconv < nev ){
				std::cout << "\n\n\tNot all the targeted eigenvalues converged to the prescribed tolerance...\t";
				std::cout << "\tTargeted eigenvalues: " << nev << "\n\t" << "Converged: " << nconv << "\n\n";
			}
			else{
				std::cout << "\tTargeted eigenvalues: " << nev << "\n\t" << "Converged: " << nconv << "\n\n";
			}
	
			
			// Copy to the designed structures			
			results.energyEigenvalues[symmetrySector] = eigenvalues;
			results.eigenVectors[symmetrySector] = eigenvectors;

			return eigenvalues;
		}

		Eigen::VectorXd torus::singleDiagonalization(std::pair<int,int> magneticTranslationsEigenvalues, double x_hopping, double y_hopping, double theta_x, double theta_y, double interactionScale, double anisotropyScale_x, double anisotropyScale_y){
			// Set the magnetic translation momenta
			tx_eigenvalue = magneticTranslationsEigenvalues.first % (nx/magnetic_translation);
			ty_eigenvalue = magneticTranslationsEigenvalues.second % (ny);
			
			kx = 2.*M_PI / (nx/magnetic_translation) * tx_eigenvalue;
			ky = 2.*M_PI / (ny) * ty_eigenvalue;
			
			symmetrySector = tx_eigenvalue * ny + ty_eigenvalue;
									
			// Set the twist angles
			twist_angle_x = theta_x;
			twist_angle_y = theta_y;
			
			// Now I store the groups of states (within each group related by the magnetic translations) 
			// which can form eigenvectors of the magnetic translations with the given eigenvalues 
			// I also build a "map" which maps the relevant groups of states to a sequence of increasing integers
			statesInSector[symmetrySector].resize(0);
			statesInSector[symmetrySector].reserve( fockSpace.symmetry_connected_focks.size() );
			
			for(uint state=0; state<fockSpace.symmetryGroupInverse.size(); state++){
				int d_x = fockSpace.symmetryGroupPeriods[state].dx;
				int d_y = fockSpace.symmetryGroupPeriods[state].dy;
				
				int rx = ( tx_eigenvalue * d_x ) % ( nx/magnetic_translation );
				int ry = ( ty_eigenvalue * d_y ) % ( ny );
				
				if( fockSpace.symmetryGroupPeriods[state].extraSymmetry == false ){
					if( rx == 0 and ry == 0 ){
						statesInSector[symmetrySector].push_back(state);
						/*
						int reference_state_index = fockSpace.symmetryGroupInverse[state][0];
						std::vector<int> fock = fockSpace.unsymmetrized_focks[reference_state_index];
						std::cout << "\nHigher symmetry reference state:\t(dx, dy) = (" << d_x << ", " << d_y << ")\t(rx, ry) = (" << rx << ", " << ry << ")\n";
						std::vector<int> configuration( squareDimension, 0 );
						for(auto site : fock){
							configuration[site] += 1;
						}
						for(int j=0; j<ny; j++){
							for(int i=0; i<nx; i++){
								std::cout << configuration[ fockSpace.lattice2array(i,j) ] << " ";
							}
							std::cout << "\n";
						}
						//*/
					}
				}
				else{
					int d = fockSpace.symmetryGroupPeriods[state].d;
					
					int px = fockSpace.symmetryGroupPeriods[state].px;
					int py = fockSpace.symmetryGroupPeriods[state].py;
					 
					bool condition1 = ( tx_eigenvalue * px * ( ny ) + ty_eigenvalue * py * ( nx/magnetic_translation ) ) % symmetry_sectors != 0 ? true : false;
					bool condition2 = ( ( tx_eigenvalue * px * ( ny ) + ty_eigenvalue * py * ( nx/magnetic_translation ) ) * d_x*d_y ) % ( d * symmetry_sectors ) == 0 ? true : false;
					
					bool vanishes = condition1 and condition2;
					
					if( rx == 0 and ry == 0 and !vanishes ){
						statesInSector[symmetrySector].push_back(state);
						/*
						int reference_state_index = fockSpace.symmetryGroupInverse[state][0];
						std::vector<int> fock = fockSpace.unsymmetrized_focks[reference_state_index];
						std::cout << "\nLower symmetry reference state:\t(dx, dy) = (" << d_x << ", " << d_y << ")\t(rx, ry) = (" << rx << ", " << ry << ")\t(px, py) = (" << px << ", " << py << ")\n";
						std::vector<int> configuration( squareDimension, 0 );
						for(auto site : fock){
							configuration[site] += 1;
						}
						for(int j=0; j<ny; j++){
							for(int i=0; i<nx; i++){
								std::cout << configuration[ fockSpace.lattice2array(i,j) ] << " ";
							}
							std::cout << "\n";
						}					
						//*/
					}
				}
			}
			
			map[symmetrySector].resize( fockSpace.symmetryGroupInverse.size() );
			for(uint index=0; index<fockSpace.symmetryGroupInverse.size(); index++){
				map[symmetrySector][ index ] = -1;
			}
			for(uint index=0; index<statesInSector[symmetrySector].size(); index++){
				// The index will be -1 unless the group of states takes part in the game
				map[symmetrySector][ statesInSector[symmetrySector][index] ] = index;
			}
			
			// Hamiltonian coefficients
			Jx = x_hopping;
			Jy = y_hopping;
			Uinteraction = interactionScale;
			Uanisotropy_X = anisotropyScale_x;
			Uanisotropy_Y = anisotropyScale_y;

			if( maxParticlesPerSite == 1 ){
				printf("Many-particle Hamiltonian: hoppings (Jx,Jy)=(%g,%g), hard-core bosons with anisotropic interaction strengths (ux=%g, uy=%g), at flux alpha=%g\n", Jx, Jy, Uanisotropy_X, Uanisotropy_Y, alpha);
			}
			else{
				printf("Many-particle Hamiltonian: hoppings (Jx,Jy)=(%g,%g), Uint=%g with anisotropic interaction strengths (ux=%g, uy=%g), MaxOccupationPerSite=%d, at flux alpha=%g\n", Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, maxParticlesPerSite, alpha);
			}
			
			std::cout << "Diagonalizing the (kx,ky) = (" <<  tx_eigenvalue << ", " << ty_eigenvalue << ") symmetry sector of the Hamiltonian" << "\n";
			std::cout << "\tThere are " << statesInSector[symmetrySector].size() << " states in such a sector\n";
			
			return diagonalize();
		}
		
		// Observables
		Eigen::MatrixXd torus::density_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector ){
			// 0) Momentum sectors
			int tx = momentum_sector.first;
			int ty = momentum_sector.second;

			double momentum_x = 2.*M_PI / (nx/magnetic_translation) * tx;
			double momentum_y = 2.*M_PI / (ny) * ty;

			int symm_sect = tx * ny + ty;

			// 1) Compute the density operator matrix elements between the symmetrized Fock states
			std::vector<std::vector<double>> matrixElements( statesInSector[symm_sect].size(), std::vector<double>( squareDimension , 0.) );
						
			// Fix the initial Fock state
			for( uint initialState = 0; initialState<statesInSector[symm_sect].size(); initialState++ ){
				// Fix an initial state within the symmetry sector (the reference state)
				int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ][0];

				// Find its symmetry group
				int state_group = fockSpace.symmetryGroup[initialStateIndex];

				int group_dim = (double)fockSpace.symmetryGroupInverse[state_group].size();

				int dx = fockSpace.symmetryGroupPeriods[state_group].dx;
				int dy = fockSpace.symmetryGroupPeriods[state_group].dy;

				// Make a copy of the reference vector
				std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];
				std::vector<int> rotated_final_configuration(N);

				// Copy the particle positions to a non-sparse configuration vector
				std::vector<int> extendedConfiguration( squareDimension, 0 );
				for(auto site : configuration){
					extendedConfiguration[site] += 1;
				}
				
				// Start the actual matrix elements computation: we do so by fixing the lattice site and then computing the matrix element for each such choice
				for(int site=0; site<squareDimension; site++){
					std::pair<int,int> xy = fockSpace.array2lattice( site );
					int x = xy.first;
					int y = xy.second;
												
					// Loop over the symmetry transormations
					std::complex<double> tmp = 0.;

					if( dx*dy == group_dim ){
						// Loop over the symmetry transormations
						for(int m=0; m<nx/magnetic_translation; m++){
							// Compute the contributions from the rotated Fock states
							std::complex<double> GammaX = 0.;
							for(int mp=0; mp<nx/magnetic_translation; mp++){
								if( m % dx == mp % dx ){
									GammaX += std::exp( 1.i * momentum_x * (m-mp) );
								}
							}
							
							for(int n=0; n<ny; n++){
								std::complex<double> GammaY = 0.;		
								for(int np=0; np<ny; np++){
									if( n % dy == np % dy ){
										GammaY += std::exp( 1.i * momentum_y * (n-np) );
									}
								}
								
								tmp += extendedConfiguration[ fockSpace.lattice2array( xy ) ] * GammaX * GammaY;
															
								// Translate along y
								xy = fockSpace.invTy( xy );
							}
										
							// After having translated along y (to get back to the original configuration), translate along x
							xy = fockSpace.invTx( fockSpace.invTy( xy ) );
						}
					}
					else{					
						for(int m=0; m<nx/magnetic_translation; m++){
							for(int n=0; n<ny; n++){
								std::complex<double> Gamma = 0.;

								for(int mp=0; mp<nx/magnetic_translation; mp++){
									for(int np=0; np<ny; np++){
										for(uint elem=0; elem<N; elem++){
											int tmp_site_flattened = fockSpace.unsymmetrized_focks[initialStateIndex][elem];				

											std::pair<int,int> tmp_xy = fockSpace.array2lattice( tmp_site_flattened );
											tmp_xy = fockSpace.Umn(tmp_xy, mp-m, np-n);

											rotated_final_configuration[elem] = fockSpace.lattice2array(tmp_xy);
										}

										if( fockSpace.tagSearch( fockSpace.tag( rotated_final_configuration ) ) == initialStateIndex ){
											Gamma += std::exp( 1.i * ( momentum_x * (m-mp) + momentum_y * (n-np) ));
										}

									}
								}
															
								tmp += extendedConfiguration[ fockSpace.lattice2array( xy ) ] * Gamma;
															
								// Translate along y
								xy = fockSpace.invTy( xy );
							}
										
							// After having translated along y (to get back to the original configuration), translate along x
							xy = fockSpace.invTx( fockSpace.invTy( xy ) );
						}
					}

					// Normalize the result
					tmp *= (double)group_dim / (double)(symmetry_sectors*symmetry_sectors);		

					matrixElements[initialState][site] = std::real(tmp);

					if( std::imag( tmp ) > 1e-8 * std::real( tmp ) ){
						std::cerr << "Some error occurred when computing the density\n";
						exit(1);
					}
				}

				// Check for particle number conservation
				double particle_number_conservation_check = 0.;
				for(int x=0; x<nx; x++){
					for(int y=0; y<ny; y++){
						particle_number_conservation_check += matrixElements[initialState][ fockSpace.lattice2array(x, y) ];
					}
				}


				if( std::abs(particle_number_conservation_check-N) > 1.e-6 ){
					std::cout << "Something's wrong! The code counted N = " << particle_number_conservation_check << " in the symmetrized version of this Fock state, at momentum (" << tx << "," << ty << ")\n";
					std::cout << "dx dy = " << fockSpace.symmetryGroupPeriods[state_group].dx * fockSpace.symmetryGroupPeriods[state_group].dy << "\t d = " << fockSpace.symmetryGroupInverse[state_group].size() << "\n\n";

					for(int y=0; y<ny; y++){
						for(int x=0; x<nx; x++){
							std::cout << extendedConfiguration[ fockSpace.lattice2array( std::make_pair(x, y) ) ] << " ";
						}
						std::cout << "\n";
					}
					std::cout << "\n\n";
					//exit(1);
				}

			}
			
			// 2) Rotate the computed matrix element onto the eigenvector
			Eigen::MatrixXd density( nx, ny );
			density.setZero();

			for(uint fock=0; fock<statesInSector[symm_sect].size(); fock++){
				double weight = std::norm( quantum_state[fock] );
				for(int x=0; x<nx; x++){
					for(int y=0; y<ny; y++){
						density(x, y) += weight * matrixElements[fock][ fockSpace.lattice2array(x, y) ];
					}
				}
			}

			double norm = 0.;
			for(int x=0; x<nx; x++){
				for(int y=0; y<ny; y++){
					norm += density(x,y);
				}
			}

			if( std::abs(norm-N) > 1.e-6 ){
				std::cerr << "\nViolation of particle number conservation!!! Check the code\n";
				exit(1);
			}

			return density;
		}
		
		Eigen::MatrixXd torus::densityDensityCorrelationFunction_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector ){
			// 0) Momentum sectors
			int tx = momentum_sector.first;
			int ty = momentum_sector.second;

			double momentum_x = 2.*M_PI / (nx/magnetic_translation) * tx;
			double momentum_y = 2.*M_PI / (ny) * ty;

			int symm_sect = tx * ny + ty;


			// 1) Compute the density-density correlator matrix elements between the symmetrized Fock states
			// n_ij n_origin
			std::pair<int,int> origin = std::make_pair( (int)(0.5*nx), (int)(0.5*ny) );
			std::vector<std::vector<double>> matrixElements( statesInSector[symm_sect].size(), std::vector<double>( squareDimension , 0.) );
			
			// Fix the initial Fock state
			for( uint initialState = 0; initialState<statesInSector[symm_sect].size(); initialState++ ){
				// Fix an initial state within the symmetry sector (the reference state)
				int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ][0];

				// Find its symmetry group
				int state_group = fockSpace.symmetryGroup[initialStateIndex];

				int group_dim = (double)fockSpace.symmetryGroupInverse[state_group].size();

				int dx = fockSpace.symmetryGroupPeriods[state_group].dx;
				int dy = fockSpace.symmetryGroupPeriods[state_group].dy;

				// Make a copy of the reference vector
				std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];
				std::vector<int> rotated_final_configuration(N);

				// Copy the particle positions to a non-sparse configuration vector
				std::vector<int> extendedConfiguration( squareDimension, 0 );
				for(auto site : configuration){
					extendedConfiguration[site] += 1;
				}
				
				// Start the actual matrix elements computation: we do so by fixing the lattice site and then computing the matrix element for each such choice
				for(int site=0; site<squareDimension; site++){
					std::pair<int,int> xy = fockSpace.array2lattice( site );
					int x = xy.first;
					int y = xy.second;
							
					std::complex<double> tmp = 0.;
					
					// Loop over the symmetry transormations
					std::pair<int, int> shifted_origin = origin;
					if( dx*dy == group_dim ){
						// Loop over the symmetry transormations
						for(int m=0; m<nx/magnetic_translation; m++){
							// Compute the contributions from the rotated Fock states
							std::complex<double> GammaX = 0.;
							for(int mp=0; mp<nx/magnetic_translation; mp++){
								if( m % dx == mp % dx ){
									GammaX += std::exp( 1.i * momentum_x * (m-mp) );
								}
							}
							
							for(int n=0; n<ny; n++){
								std::complex<double> GammaY = 0.;		
								for(int np=0; np<ny; np++){
									if( n % dy == np % dy ){
										GammaY += std::exp( 1.i * momentum_y * (n-np) );
									}
								}

								if( xy != shifted_origin ){
									tmp += extendedConfiguration[ fockSpace.lattice2array( xy ) ] * extendedConfiguration[ fockSpace.lattice2array( shifted_origin ) ] * GammaX * GammaY;
								}
								else{
									tmp += extendedConfiguration[ fockSpace.lattice2array( xy ) ] * ( extendedConfiguration[ fockSpace.lattice2array( shifted_origin ) ] - 1. ) * GammaX * GammaY;
								}
															
								// Translate along y
								xy = fockSpace.invTy( xy );	
								shifted_origin = fockSpace.invTy( shifted_origin );
							}
										
							// After having translated along y (to get back to the original configuration), translate along x
							xy = fockSpace.invTx( fockSpace.invTy( xy ) );
							shifted_origin = fockSpace.invTx( fockSpace.invTy( shifted_origin ) );
						}						
					}
					else{
						for(int m=0; m<nx/magnetic_translation; m++){
							for(int n=0; n<ny; n++){
								// Compute the contributions from the rotated Fock states
								std::complex<double> Gamma = 0.;
								for(int mp=0; mp<nx/magnetic_translation; mp++){
									for(int np=0; np<ny; np++){
										for(uint elem=0; elem<N; elem++){
											int tmp_site_flattened = fockSpace.unsymmetrized_focks[initialStateIndex][elem];				

											std::pair<int,int> tmp_xy = fockSpace.array2lattice( tmp_site_flattened );
											tmp_xy = fockSpace.Umn(tmp_xy, mp-m, np-n);

											rotated_final_configuration[elem] = fockSpace.lattice2array(tmp_xy);
										}

										if( fockSpace.tagSearch( fockSpace.tag( rotated_final_configuration ) ) == initialStateIndex ){
											Gamma += std::exp( 1.i * ( momentum_x * (m-mp) + momentum_y * (n-np) ));
										}

									}
								}
								
								if( xy != shifted_origin ){
									tmp += extendedConfiguration[ fockSpace.lattice2array( xy ) ] * extendedConfiguration[ fockSpace.lattice2array( shifted_origin ) ] * Gamma;
								}
								else{
									tmp += extendedConfiguration[ fockSpace.lattice2array( xy ) ] * ( extendedConfiguration[ fockSpace.lattice2array( shifted_origin ) ] - 1. ) * Gamma;
								}
															
								// Translate along y
								xy = fockSpace.invTy( xy );	
								shifted_origin = fockSpace.invTy( shifted_origin );
							}
										
							// After having translate along y (to get back to the original configuration), translate along x
							xy = fockSpace.invTx( fockSpace.invTy( xy ) );
							shifted_origin = fockSpace.invTx( fockSpace.invTy( shifted_origin ) );
						}
					}
							
					// Normalize the result
					tmp *= (double)group_dim /  (double)(symmetry_sectors*symmetry_sectors);
												
					matrixElements[initialState][site] = std::real( tmp );
					
					if( std::imag( tmp ) > 1e-6 * std::real( tmp ) ){
						std::cout << "Some error occurred when computing the density\n";
						exit(1);
					}
				}
								
			}

			// 2) Rotate the computed matrix element onto the eigenvector
			Eigen::MatrixXd correlation_function( nx, ny );
						
			for(int x=0; x<nx; x++){
				for(int y=0; y<ny; y++){
					correlation_function(x, y) = 0;
					
					for(uint fock=0; fock<statesInSector[symm_sect].size(); fock++){
						correlation_function(x, y) += std::norm( quantum_state[fock] ) * matrixElements[fock][ fockSpace.lattice2array(x, y) ];
					}
				}
			}
						
			return correlation_function;
		}

		Eigen::MatrixXcd torus::twoPointGreenFunction_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector ){
			// Momentum sectors
			int tx = momentum_sector.first;
			int ty = momentum_sector.second;

			double momentum_x = 2.*M_PI / (nx/magnetic_translation) * tx;
			double momentum_y = 2.*M_PI / (ny) * ty;

			int symm_sect = tx * ny + ty;

			// For each ij, compute the relevant matrix elements and rotate them onto the eigenvector
			Eigen::MatrixXcd twoPointFunction(nx, ny);
			std::pair<int,int> origin = std::make_pair( (int)(0.5*nx), (int)(0.5*ny) );
			
			for(int X=0; X<nx; X++){
				for(int Y=0; Y<ny; Y++){
					// Compute the matrix elements as a sparse matrix
					size_t size_guess = N * statesInSector[symm_sect].size(); // In the worst case, the reference state (choosen among the statesInSector[symm_sect].size() possible ones) has N occupied sites and each of them can get annihilated by a_{U(ij)} for some symmetry operation U
					
					std::vector<T> list;
					list.reserve( size_guess );

					// Fix the initial Fock state
					for( uint initialState = 0; initialState<statesInSector[symm_sect].size(); initialState++ ){						
						// Fix an initial state within the symmetry sector (the reference state)
						int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ][0];

						// Make a copy of the reference vector
						std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];
						std::vector<int> rotated_final_configuration(N);

						// Copy the particle positions to a non-sparse configuration vector
						std::vector<int> extendedConfiguration( squareDimension, 0 );
						for(auto site : configuration){
							extendedConfiguration[site] += 1;
						}
													
						// Loop over the symmetry transormations
						std::pair<int, int> shifted_origin = std::make_pair( origin.first, origin.second );
						std::pair<int, int> shifted_ij = std::make_pair( X, Y );
						
						for(int m=0; m<nx/magnetic_translation; m++){
							for(int n=0; n<ny; n++){
								// Position at which we annihilate
								int shifted_origin_flattened = fockSpace.lattice2array( shifted_origin );
								
								// Check whether we can annihilate; if we can, annihilate and update the matrix element
								if( extendedConfiguration[shifted_origin_flattened] > 0 ){
									// Annihilate
									double fock_normalization = std::sqrt( extendedConfiguration[shifted_origin_flattened]-- );
									
									// Position at which we create
									int shifted_ij_flattened = fockSpace.lattice2array( shifted_ij );
									
									// Check whether we can create; if we can, create and update the matrix element
									if( extendedConfiguration[shifted_ij_flattened] < maxParticlesPerSite ){
										// Create
										fock_normalization *= std::sqrt( ++extendedConfiguration[shifted_ij_flattened] );

										// Compute the tag, look it up
										double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
										int state = fockSpace.tagSearch( hash );
										int state_group = fockSpace.symmetryGroup[ state ];								
										int finalState = map[symm_sect][ state_group ];
										
										if( finalState != -1 ){
											int finalState_referenceIndex = fockSpace.symmetryGroupInverse[ state_group ][0];	

											int dx = fockSpace.symmetryGroupPeriods[state_group].dx;
											int dy = fockSpace.symmetryGroupPeriods[state_group].dy;
											int final_group_dim = fockSpace.symmetryGroupInverse[ state_group ].size();

											int initial_group_dim = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ].size();
											

											std::complex<double> Gamma = 0.;

											if(dx*dy == final_group_dim){
												// Compute the two phase factors
												int x_translations_number = fockSpace.distanceFromReference[state].first;
												std::complex<double> GammaX = 0.;
												for(int mp=0; mp<nx/magnetic_translation; mp++){
													if( ( m + x_translations_number ) % dx == mp % dx ){
														GammaX += std::exp( 1.i * momentum_x * (m-mp) );
													}
												}
												
												int y_translations_number = fockSpace.distanceFromReference[state].second;
												std::complex<double> GammaY = 0.;
												for(int np=0; np<ny; np++){
													if( ( n + y_translations_number ) % dy == np % dy){
														GammaY += std::exp( 1.i * momentum_y * (n-np) );
													}
												}

												Gamma = GammaX * GammaY;
											}
											else{
												for(int mp=0; mp<nx/magnetic_translation; mp++){
													for(int np=0; np<ny; np++){
														for(uint elem=0; elem<N; elem++){
															int tmp_site_flattened = fockSpace.unsymmetrized_focks[finalState_referenceIndex][elem];				

															std::pair<int,int> tmp_xy = fockSpace.array2lattice( tmp_site_flattened );
															tmp_xy = fockSpace.Umn(tmp_xy, mp-m, np-n);

															rotated_final_configuration[elem] = fockSpace.lattice2array(tmp_xy);
														}

														if( fockSpace.tagSearch( fockSpace.tag( rotated_final_configuration ) ) == state ){
															Gamma += std::exp( 1.i * ( momentum_x * (m-mp) + momentum_y * (n-np) ));
														}

													}
												}
											}
											
											double symmetry_normalization = std::sqrt( (double)(initial_group_dim*final_group_dim) ) / std::pow(symmetry_sectors, 2);

											std::complex<double> matrix_element = symmetry_normalization * fock_normalization * Gamma;
											
											if( std::abs( matrix_element ) > 1e-12 ){
												list.push_back(T(finalState, initialState, matrix_element));
											}							
										}
																				
										// Reset the configuration (undo creation)
										extendedConfiguration[shifted_ij_flattened]--;
									}
									
									// Reset the configuration (undo annihilation)
									extendedConfiguration[shifted_origin_flattened]++;
								}
																
								// Translate along Y the points
								shifted_origin = fockSpace.invTy( shifted_origin );
								shifted_ij = fockSpace.invTy( shifted_ij );	
							}
							
							// Translate along Y the points (so they go back to what they were in the beginning, i.e. the untranslated point corresponding to n=0) and along X
							shifted_origin = fockSpace.invTx( fockSpace.invTy( shifted_origin ) );
							shifted_ij =  fockSpace.invTx( fockSpace.invTy( shifted_ij ) );
						}	
					}

					if( list.size() > size_guess ){
						std::cout << "\n\n\nOne (or more) resize operations were needed (!!!). The matrix is probably less sparse than you think it is!\n\n\n";
					}

					Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> matrix_elements( statesInSector[symm_sect].size(), statesInSector[symm_sect].size() );
					matrix_elements.setFromTriplets(list.begin(), list.end());
					
					// Rotate them onto the eigenvectors
					twoPointFunction(X, Y) = quantum_state.adjoint() * matrix_elements * quantum_state;
				}
			}

			return twoPointFunction;
		}

		// Lowest single-band orbital analysis
		double torus::lowestBandProjector( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector ){
			// 0. If not determined, compute the single particle orbitals
			if( lpb == false ){
				std::cout << "\tComputing the single particle orbitals... ";
				fflush(stdout);
				singleParticleOrbitalsCompute();
				std::cout << "Done\n";
			}

			// 1. Set the momenta
			int tx_state = momentum_sector.first;
			int ty_state = momentum_sector.second;

			double momentum_x = 2.*M_PI / (nx/magnetic_translation) * tx_state;
			double momentum_y = 2.*M_PI / (ny) * ty_state;

			int symm_sect = tx_state * ny + ty_state;


			// 2. Compute the propagator
			std::cout << "\tComputing the propagator... ";
			fflush(stdout);

			Eigen::MatrixXcd propagator(nx*ny, nx*ny);
			propagator.setZero();

			for(uint tx=0; tx<nx/magnetic_translation; tx++){
				for(uint ty=0; ty<ny; ty++){

					for(uint x1=0; x1<nx; x1++){
						for(uint y1=0; y1<ny; y1++){

							std::complex<double> psi_1 = lowestSingleParticleBand(tx, ty, x1, y1);

							for(uint x2=0; x2<nx; x2++){
								for(uint y2=0; y2<ny; y2++){

									std::complex<double> psi_2 = lowestSingleParticleBand(tx, ty, x2, y2);

									propagator(x1+nx*y1,x2+nx*y2) += std::conj(psi_2) * psi_1;
								}
							}
						}
					}
				}
			}
			std::cout << "Done\n";

			// 2. Compute the projector
			std::cout << "\tComputing the projector... ";
			fflush(stdout);

			std::complex<double> projector = 0.;

			for(int Xcr=0; Xcr<nx; Xcr++){
				for(int Ycr=0; Ycr<ny; Ycr++){

					for(int Xann=0; Xann<nx; Xann++){
						for(int Yann=0; Yann<ny; Yann++){					
							
							// Compute the matrix elements as a sparse matrix
							size_t size_guess = N * statesInSector[symm_sect].size(); // In the worst case, the reference state (choosen among the statesInSector[symm_sect].size() possible ones) has N occupied sites and each of them can get annihilated by a_{U(ij)} for some symmetry operation U
					
							std::vector<T> list;
							list.reserve( size_guess );

							// Fix the initial Fock state
							for( uint initialState = 0; initialState<statesInSector[symm_sect].size(); initialState++ ){								
								// Fix an initial state within the symmetry sector (the reference state)
								int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ][0];

								// Make a copy of the reference vector
								std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];
								std::vector<int> rotated_final_configuration(N);

								// Copy the particle positions to a non-sparse configuration vector
								std::vector<int> extendedConfiguration( squareDimension, 0 );
								for(auto site : configuration){
									extendedConfiguration[site] += 1;
								}
															
								// Loop over the symmetry transormations
								std::pair<int, int> shifted_cr = std::make_pair( Xcr, Ycr );
								std::pair<int, int> shifted_ann = std::make_pair( Xann, Yann );
								
								for(int m=0; m<nx/magnetic_translation; m++){
									for(int n=0; n<ny; n++){
										// Position at which we annihilate
										int shifted_ann_flattened = fockSpace.lattice2array( shifted_ann );
										
										// Check whether we can annihilate; if we can, annihilate and update the matrix element
										if( extendedConfiguration[shifted_ann_flattened] > 0 ){
											// Annihilate
											double fock_normalization = std::sqrt( extendedConfiguration[shifted_ann_flattened]-- );
											
											// Position at which we create
											int shifted_cr_flattened = fockSpace.lattice2array( shifted_cr );
											
											// Check whether we can create; if we can, create and update the matrix element
											if( extendedConfiguration[shifted_cr_flattened] < maxParticlesPerSite ){
												// Create
												fock_normalization *= std::sqrt( ++extendedConfiguration[shifted_cr_flattened] );

												// Compute the tag, look it up
												double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
												int state = fockSpace.tagSearch( hash );
												int state_group = fockSpace.symmetryGroup[ state ];								
												int finalState = map[symm_sect][ state_group ];
												
												if( finalState != -1 ){
													int finalState_referenceIndex = fockSpace.symmetryGroupInverse[ state_group ][0];	

													int dx = fockSpace.symmetryGroupPeriods[state_group].dx;
													int dy = fockSpace.symmetryGroupPeriods[state_group].dy;
													int final_group_dim = fockSpace.symmetryGroupInverse[ state_group ].size();

													int initial_group_dim = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ].size();

													std::complex<double> Gamma = 0.;

													if(dx*dy == final_group_dim){
														int x_translations_number = fockSpace.distanceFromReference[state].first;
														std::complex<double> GammaX = 0.;
														for(int mp=0; mp<nx/magnetic_translation; mp++){
															if( ( m + x_translations_number ) % dx == mp % dx ){
																GammaX += std::exp( 1.i * momentum_x * (m-mp) );
															}
														}
														
														int y_translations_number = fockSpace.distanceFromReference[state].second;
														std::complex<double> GammaY = 0.;
														for(int np=0; np<ny; np++){
															if( ( n + y_translations_number ) % dy == np % dy ){
																GammaY += std::exp( 1.i * momentum_y * (n-np) );
															}
														}

														Gamma = GammaX * GammaY;
													}
													else{
														for(int mp=0; mp<nx/magnetic_translation; mp++){
															for(int np=0; np<ny; np++){
																for(uint elem=0; elem<N; elem++){
																	int tmp_site_flattened = fockSpace.unsymmetrized_focks[finalState_referenceIndex][elem];				

																	std::pair<int,int> tmp_xy = fockSpace.array2lattice( tmp_site_flattened );
																	tmp_xy = fockSpace.Umn(tmp_xy, mp-m, np-n);

																	rotated_final_configuration[elem] = fockSpace.lattice2array(tmp_xy);
																}

																if( fockSpace.tagSearch( fockSpace.tag( rotated_final_configuration ) ) == state ){
																	Gamma += std::exp( 1.i * ( momentum_x * (m-mp) + momentum_y * (n-np) ));
																}

															}
														}
													}

													double symmetry_normalization = std::sqrt( (double)(initial_group_dim*final_group_dim) ) / std::pow(symmetry_sectors, 2);

													std::complex<double> matrix_element = symmetry_normalization * fock_normalization * Gamma;
													
													if( std::abs( matrix_element ) > 1e-12 ){
														list.push_back(T(finalState, initialState, matrix_element));
													}							
												}
																						
												// Reset the configuration (undo creation)
												extendedConfiguration[shifted_cr_flattened]--;
											}
											
											// Reset the configuration (undo annihilation)
											extendedConfiguration[shifted_ann_flattened]++;
										}
																		
										// Translate along Y the points
										shifted_ann = fockSpace.invTy( shifted_ann );
										shifted_cr = fockSpace.invTy( shifted_cr );
									}
									
									// Translate along Y the points (so they go back to what they were in the beginning, i.e. the untranslated point corresponding to n=0) and along X
									shifted_ann = fockSpace.invTx( fockSpace.invTy( shifted_ann ) );
									shifted_cr =  fockSpace.invTx( fockSpace.invTy( shifted_cr ) );
								}
							}

							if( list.size() > size_guess ){
								std::cout << "\n\n\nOne (or more) resize operations were needed (!!!). The matrix is probably less sparse than you think it is!\n\n\n";
							}

							Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> matrix_elements( statesInSector[symm_sect].size(), statesInSector[symm_sect].size() );
							matrix_elements.setFromTriplets(list.begin(), list.end());
							
							// Rotate them onto the eigenvectors
							std::complex<double> expectation_value = quantum_state.adjoint() * matrix_elements * quantum_state;

							// Update the projector
							projector += propagator(Xcr+nx*Ycr,Xann+nx*Yann) * expectation_value;
						}
					}
				}
			}

			if( std::imag(projector) > 1.e-6 ){
				std::cerr << "\nProjector expectation value has a non-zero imaginary part! Check the source code\n";
				exit(1);
			}

			std::cout << "Done\n";			

			return std::real(projector);
		}

		Eigen::MatrixXcd torus::fourPointGreenFunction_momentumSpace_compute( const Eigen::VectorXcd &quantum_state, const std::pair<int, int> &momentum_sector ){
			if( p != 1 ){
				std::cout << "\n\nThis routine expects p=1 - namely Landau level like bands\n\n";

				Eigen::MatrixXcd empty(nx*ny/magnetic_translation, nx*ny/magnetic_translation);
				empty.setZero();

				return empty;
			}
			if( 2*N != nx or p*ny != magnetic_translation ){
				std::cout << "\n\nThis routine expects coomensuration: rho1D = " << (double)N/nx << " nu = " << (double)(N)/(nx*ny*p/magnetic_translation) << "\n\n";

				Eigen::MatrixXcd empty(nx*ny/magnetic_translation, nx*ny/magnetic_translation);
				empty.setZero();

				return empty;
			}
			
			// 0. If not determined, compute the single particle orbitals
			if( wo == false ){
				std::cout << "\tComputing the single particle orbitals... ";
				fflush(stdout);
				singleParticleOrbitalsCompute();
				std::cout << "Done\n";
			}

			// 1. Set the momenta
			int tx_state = momentum_sector.first;
			int ty_state = momentum_sector.second;

			double momentum_x = 2.*M_PI / (nx/magnetic_translation) * tx_state;
			double momentum_y = 2.*M_PI / (ny) * ty_state;

			int symm_sect = tx_state * ny + ty_state;

			// 2. Compute the correlation function
			Eigen::MatrixXcd correlator(nx*ny/magnetic_translation, nx*ny/magnetic_translation);
			correlator.setZero();

			int percentage = 0, new_percentage;
			uint index = 0;

			size_t size_guess = (N-1) * N * statesInSector[symm_sect].size();

			std::vector<T> tmp_list;
			tmp_list.reserve( size_guess );

			for(int Xcr1=0; Xcr1<nx; Xcr1++){
				for(int Ycr1=0; Ycr1<ny; Ycr1++){

					for(int Xcr2=0; Xcr2<nx; Xcr2++){
						for(int Ycr2=0; Ycr2<ny; Ycr2++){

							for(int Xann1=0; Xann1<nx; Xann1++){
								for(int Yann1=0; Yann1<ny; Yann1++){

									for(int Xann2=0; Xann2<nx; Xann2++){
										for(int Yann2=0; Yann2<ny; Yann2++){
											new_percentage = (int)((double)( index++ ) / std::pow(nx*ny,4) * 100);
											if( new_percentage != percentage ){
												percentage = new_percentage;
												progress_bar( percentage );
											}

											// Compute the matrix elements as a sparse matrix
											tmp_list.resize( 0 );

											// Fix the initial Fock state
											for( uint initialState = 0; initialState<statesInSector[symm_sect].size(); initialState++ ){
												// Fix an initial state within the symmetry sector (the reference state)
												int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ][0];

												// Make a copy of the reference vector
												std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];
												std::vector<int> rotated_final_configuration(N);

												// Copy the particle positions to a non-sparse configuration vector
												std::vector<int> extendedConfiguration( squareDimension, 0 );
												for(auto site : configuration){
													extendedConfiguration[site] += 1;
												}

												// Loop over the symmetry transormations
												std::pair<int, int> shifted_cr1 = std::make_pair( Xcr1, Ycr1 );
												std::pair<int, int> shifted_cr2 = std::make_pair( Xcr2, Ycr2 );

												std::pair<int, int> shifted_ann1 = std::make_pair( Xann1, Yann1 );
												std::pair<int, int> shifted_ann2 = std::make_pair( Xann2, Yann2 );

												for(int m=0; m<nx/magnetic_translation; m++){
													for(int n=0; n<ny; n++){
														// Positions at which we annihilate
														int shifted_ann1_flattened = fockSpace.lattice2array( shifted_ann1 );
														int shifted_ann2_flattened = fockSpace.lattice2array( shifted_ann2 );

														// Check whether we can annihilate; if we can, annihilate and update the matrix element
														if( ( shifted_ann1_flattened != shifted_ann2_flattened ? ( extendedConfiguration[shifted_ann1_flattened] > 0 and extendedConfiguration[shifted_ann2_flattened] > 0 ) :
																												( extendedConfiguration[shifted_ann1_flattened] > 1 ) ) ){
															// Annihilate
															int annihilation_normalization = extendedConfiguration[shifted_ann1_flattened]--;
															annihilation_normalization *= extendedConfiguration[shifted_ann2_flattened]--;

															// Positions at which we create
															int shifted_cr1_flattened = fockSpace.lattice2array( shifted_cr1 );
															int shifted_cr2_flattened = fockSpace.lattice2array( shifted_cr2 );

															// Check whether we can create; if we can, create and update the matrix element
															if( ( shifted_cr1_flattened != shifted_cr2_flattened ? ( extendedConfiguration[shifted_cr1_flattened] < maxParticlesPerSite and extendedConfiguration[shifted_cr2_flattened] < maxParticlesPerSite ) :
																												( extendedConfiguration[shifted_cr1_flattened] < maxParticlesPerSite-1 ) ) ){
																// Create
																int creation_normalization = ++extendedConfiguration[shifted_cr1_flattened];
																creation_normalization *= ++extendedConfiguration[shifted_cr2_flattened];

																// Compute the tag, look it up
																double hash = fockSpace.tag_fromConfiguration( extendedConfiguration );
																int state = fockSpace.tagSearch( hash );
																int state_group = fockSpace.symmetryGroup[ state ];								
																int finalState = map[symm_sect][ state_group ];

																if( finalState != -1 ){
																	int finalState_referenceIndex = fockSpace.symmetryGroupInverse[ state_group ][0];	

																	int dx = fockSpace.symmetryGroupPeriods[state_group].dx;
																	int dy = fockSpace.symmetryGroupPeriods[state_group].dy;
																	int final_group_dim = fockSpace.symmetryGroupInverse[ state_group ].size();

																	int initial_group_dim = fockSpace.symmetryGroupInverse[ statesInSector[symm_sect][initialState] ].size();

																	std::complex<double> Gamma = 0.;

																	if(dx*dy == final_group_dim){
																		int x_translations_number = fockSpace.distanceFromReference[state].first;
																		std::complex<double> GammaX = 0.;
																		for(int mp=0; mp<nx/magnetic_translation; mp++){
																			if( ( m + x_translations_number ) % dx == mp % dx ){
																				GammaX += std::exp( 1.i * momentum_x * (m-mp) );
																			}
																		}

																		int y_translations_number = fockSpace.distanceFromReference[state].second;
																		std::complex<double> GammaY = 0.;
																		for(int np=0; np<ny; np++){
																			if( ( n + y_translations_number ) % dy == np % dy ){
																				GammaY += std::exp( 1.i * momentum_y * (n-np) );
																			}
																		}

																		Gamma = GammaX * GammaY;
																	}
																	else{
																		for(int mp=0; mp<nx/magnetic_translation; mp++){
																			for(int np=0; np<ny; np++){
																				for(uint elem=0; elem<N; elem++){
																					int tmp_site_flattened = fockSpace.unsymmetrized_focks[finalState_referenceIndex][elem];				

																					std::pair<int,int> tmp_xy = fockSpace.array2lattice( tmp_site_flattened );
																					tmp_xy = fockSpace.Umn(tmp_xy, mp-m, np-n);

																					rotated_final_configuration[elem] = fockSpace.lattice2array(tmp_xy);
																				}

																				if( fockSpace.tagSearch( fockSpace.tag( rotated_final_configuration ) ) == state ){
																					Gamma += std::exp( 1.i * ( momentum_x * (m-mp) + momentum_y * (n-np) ));
																				}

																			}
																		}
																	}

																	std::complex<double> matrix_element = std::sqrt( (double)(initial_group_dim*final_group_dim) ) / std::pow(symmetry_sectors, 2) * std::sqrt( (double)(annihilation_normalization * creation_normalization) ) * Gamma;

																	if( std::abs( matrix_element ) > 1e-12 ){
																		tmp_list.push_back(T(finalState, initialState, matrix_element));		
																	}							
																}

																// Reset the configuration (undo creation)
																extendedConfiguration[shifted_cr1_flattened]--;
																extendedConfiguration[shifted_cr2_flattened]--;
															}

															// Reset the configuration (undo annihilation)
															extendedConfiguration[shifted_ann1_flattened]++;
															extendedConfiguration[shifted_ann2_flattened]++;
														}

														// Translate along Y the points
														shifted_ann1 = fockSpace.invTy( shifted_ann1 );
														shifted_ann2 = fockSpace.invTy( shifted_ann2 );
														shifted_cr1 = fockSpace.invTy( shifted_cr1 );
														shifted_cr2 = fockSpace.invTy( shifted_cr2 );
													}

													// Translate along Y the points (so they go back to what they were in the beginning, i.e. the untranslated point corresponding to n=0) and along X
													shifted_ann1 = fockSpace.invTx( fockSpace.invTy( shifted_ann1 ) );
													shifted_ann2 = fockSpace.invTx( fockSpace.invTy( shifted_ann2 ) );
													shifted_cr1 =  fockSpace.invTx( fockSpace.invTy( shifted_cr1 ) );
													shifted_cr2 =  fockSpace.invTx( fockSpace.invTy( shifted_cr2 ) );
												}
											}

											if( tmp_list.size() > size_guess ){
												std::cout << "\n\n\nOne (or more) resize operations were needed (!!!). The matrix is probably less sparse than you think it is!\n\n\n";
											}
											Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> matrix_elements( statesInSector[symm_sect].size(), statesInSector[symm_sect].size() );
											matrix_elements.setFromTriplets(tmp_list.begin(), tmp_list.end());
											
											// Rotate them onto the eigenvectors
											std::complex<double> expectation_value = quantum_state.adjoint() * matrix_elements * quantum_state;
											
											//if( std::abs(expectation_value) > 1e-6 ){
											//	printf("a*(%d,%d) a*(%d,%d) a(%d,%d) a(%d,%d) = %+lf %+lfi\n", Xcr2, Ycr2, Xcr1, Ycr1, Xann2, Yann2, Xann1, Yann1, std::real(expectation_value), std::imag(expectation_value));
											//}

											for(uint m1=0; m1<nx*ny/magnetic_translation; m1++){
												// Update the correlation function
												std::complex<double> psi_q1_cr2 = lowestSingleParticleBand_WannierOrbitals(m1, Xcr2, Ycr2);
												std::complex<double> psi_q1_ann1 = lowestSingleParticleBand_WannierOrbitals(m1, Xann1, Yann1);

												//std::complex<double> psi_q1_cr2 = m1==Xcr2 ? std::exp(2.i * M_PI / ny * m1*Ycr2)/std::sqrt(ny) : 0;
												//std::complex<double> psi_q1_ann1 = m1==Xann1 ? std::exp(2.i * M_PI / ny * m1*Yann1)/std::sqrt(ny) : 0;
		
												for(uint m2=0; m2<nx*ny/magnetic_translation; m2++){
													std::complex<double> psi_q2_cr1 = lowestSingleParticleBand_WannierOrbitals(m2, Xcr1, Ycr1);
													std::complex<double> psi_q2_ann2 = lowestSingleParticleBand_WannierOrbitals(m2, Xann2, Yann2);

													//std::complex<double> psi_q2_cr1 = m2==Xcr1 ? std::exp(2.i * M_PI / ny * m2*Ycr1)/std::sqrt(ny) : 0;
													//std::complex<double> psi_q2_ann2 = m2==Xann2 ? std::exp(2.i * M_PI / ny * m2*Yann2)/std::sqrt(ny) : 0;

													correlator(m1, m2) += std::conj(psi_q1_ann1 * psi_q2_ann2) * (psi_q2_cr1 * psi_q1_cr2) * expectation_value;
												}
											}
										}
					            	}
					            }
				            }
			            }
                    }
                }
            }

			return correlator;
		}

		Eigen::Tensor<std::complex<double>, 4> torus::get_lowestSingleParticleBand(){
			// 0. If not determined, compute the single particle orbitals
			if( lpb == false ){
				std::cout << "\tComputing the single particle orbitals... ";
				fflush(stdout);
				singleParticleOrbitalsCompute();
				std::cout << "Done\n";
			}

			return lowestSingleParticleBand;
		}

		Eigen::Tensor<std::complex<double>, 3> torus::get_lowestSingleParticleBand_WannierOrbitals(){
			// 0. If not determined, compute the single particle orbitals
			if( wo == false ){
				std::cout << "\tComputing the single particle orbitals... ";
				fflush(stdout);
				singleParticleOrbitalsCompute();
				std::cout << "Done\n";
			}
			
			if( p != 1 or 2*N != nx or p*ny != magnetic_translation ){
				std::cout << "\nThere is no Landau level equivalent!\n";
			}

			return lowestSingleParticleBand_WannierOrbitals;
		}

		// Particle entanglement spectrum
		std::vector<std::pair<std::vector<int>, std::vector<int>>> torus::fockBipartititonGenerate(const std::vector<int> &v, int NA, basis::basis &basisA){
			// 1) Split the vector of N elements into two sets of vectors of NA, NB elements by running over all permutations. "Combinations" will store the elements of the first set (A)
			std::vector<std::vector<int>> combinations;
			
			int max_size = boost::math::binomial_coefficient<double>(N, NA);
			combinations.reserve( max_size );
			
			std::vector<bool> bitmask(NA, true);
			bitmask.resize(v.size(), false);

			do{
				std::vector<int> comb;
				for(size_t i=0; i<v.size(); i++){
					if(bitmask[i]){
						comb.push_back(v[i]);
					}
				}
				combinations.push_back(comb);
			} while(std::prev_permutation(bitmask.begin(), bitmask.end()));
			
			
			// 2) Do some hashing
			std::vector<double> tags( combinations.size() );
			
			for(size_t t=0; t<combinations.size(); t++){
				tags[t] = basisA.tag( combinations[t] );
			}
			
			// 3) Find duplicated tags
			std::unordered_set<double> uniqueElements;
			std::vector<int> uniqueElementsIndicesList;
			uniqueElementsIndicesList.reserve( combinations.size() );
			
			for(size_t t=0; t<tags.size(); t++){
				if(uniqueElements.find( tags[t] ) == uniqueElements.end()){
					uniqueElements.insert( tags[t] );
					uniqueElementsIndicesList.push_back(t);
				}
			}

			// 4) keep only vectors with different tags
			std::vector<std::pair<std::vector<int>, std::vector<int>>> unique_combinations( uniqueElementsIndicesList.size() );
			
			for(size_t un=0; un<uniqueElementsIndicesList.size(); un++){
				unique_combinations[un].first = combinations[ uniqueElementsIndicesList[un] ];

				// Since B=B1+B2, remove elements of B1 to B to get B2. Since for exact diagonalization purpose these vectors are small, I will simply use .erase
				std::vector<int> temp = v;
						
				for(const int& elem : unique_combinations[un].first ){
					auto it = std::find(temp.begin(), temp.end(), elem);
					if(it != temp.end()){
						temp.erase(it);
					}
				}
				unique_combinations[un].second = temp;				
			}
			
			return unique_combinations;
		}

		Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> torus::reducedDensityMatrixConstruct(int NA, std::pair<int,int> momentum_sector, const std::vector<Eigen::VectorXcd> &ground_states, std::vector<std::pair<int, int>> &ground_state_momentum_sectors){
			// A partition
			int txA = momentum_sector.first % (nx/magnetic_translation);
			int tyA = momentum_sector.second % (ny);
			
			double kxA = 2.*M_PI / (nx/magnetic_translation) * txA;
			double kyA = 2.*M_PI / (ny) * tyA;

			// Basis for the bipartitions
			basis::basis basisA(NA, nx, ny, magnetic_translation, maxParticlesPerSite, false);
			basis::basis basisB(N-NA, nx, ny, magnetic_translation, maxParticlesPerSite, false);
			
			// Symmetry sector for the A partition
			std::vector<int> statesInSector_basisA;
			std::vector<int> map_basisA;

			statesInSector_basisA.reserve( basisA.symmetry_connected_focks.size() );
				
			for(uint state=0; state<basisA.symmetryGroupInverse.size(); state++){
				int d_x = basisA.symmetryGroupPeriods[state].dx;
				int d_y = basisA.symmetryGroupPeriods[state].dy;
					
				int rx = ( txA * d_x ) % ( nx/magnetic_translation );
				int ry = ( tyA * d_y ) % ( ny );
					
				if( basisA.symmetryGroupPeriods[state].extraSymmetry == false ){
					if( rx == 0 and ry == 0 ){
						statesInSector_basisA.push_back(state);
					}
				}
				else{
					int d = basisA.symmetryGroupPeriods[state].d;
						
					int px = basisA.symmetryGroupPeriods[state].px;
					int py = basisA.symmetryGroupPeriods[state].py;
					 
					bool condition1 = ( txA * px * ( ny ) + tyA * py * ( nx/magnetic_translation ) ) % symmetry_sectors != 0 ? true : false;
					bool condition2 = ( ( txA * px * ( ny ) + tyA * py * ( nx/magnetic_translation ) ) * d_x*d_y ) % ( d * symmetry_sectors ) == 0 ? true : false;
					
					bool vanishes = condition1 and condition2;
						
					if( rx == 0 and ry == 0 and !vanishes ){
						statesInSector_basisA.push_back(state);
					}
				}
			}
				
			map_basisA.resize( basisA.symmetryGroupInverse.size() );
			for(uint index=0; index<basisA.symmetryGroupInverse.size(); index++){
				map_basisA[ index ] = -1;
			}
			for(uint index=0; index<statesInSector_basisA.size(); index++){
				// The index will be -1 unless the group of states takes part in the game
				map_basisA[ statesInSector_basisA[index] ] = index;
			}			
			
			// Initialize the relevant matrix which will need to be diagonalized
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor>  Q(statesInSector_basisA.size(), statesInSector_basisA.size());
			
			// Loop over the degenerate ground-states
			for(uint k=0; k<ground_state_momentum_sectors.size(); k++){
				// Full system
				int tx = ground_state_momentum_sectors[k].first;
				int ty = ground_state_momentum_sectors[k].second;

				//double kxGS = 2.*M_PI / (nx/magnetic_translation) * tx;
				//double kyGS = 2.*M_PI / (ny) * ty;

				int symmetrySectorGS = tx * ny + ty;

				// B partition
				int txB = (tx - txA + nx/magnetic_translation) % (nx/magnetic_translation);
				int tyB = (ty - tyA + ny) % (ny);
				
				double kxB = 2.*M_PI / (nx/magnetic_translation) * txB;
				double kyB = 2.*M_PI / (ny) * tyB;
				
				std::vector<int> statesInSector_basisB;
				std::vector<int> map_basisB;

				statesInSector_basisB.reserve( basisB.symmetry_connected_focks.size() );
				
				for(uint state=0; state<basisB.symmetryGroupInverse.size(); state++){
					int d_x = basisB.symmetryGroupPeriods[state].dx;
					int d_y = basisB.symmetryGroupPeriods[state].dy;
					
					int rx = ( txB * d_x ) % ( nx/magnetic_translation );
					int ry = ( tyB * d_y ) % ( ny );
					
					if( basisB.symmetryGroupPeriods[state].extraSymmetry == false ){
						if( rx == 0 and ry == 0 ){
							statesInSector_basisB.push_back(state);
						}
					}
					else{
						int d = basisB.symmetryGroupPeriods[state].d;
						
						int px = basisB.symmetryGroupPeriods[state].px;
						int py = basisB.symmetryGroupPeriods[state].py;
						 
						bool condition1 = ( txB * px * ( ny ) + tyB * py * ( nx/magnetic_translation ) ) % symmetry_sectors != 0 ? true : false;
						bool condition2 = ( ( txB * px * ( ny ) + tyB * py * ( nx/magnetic_translation ) ) * d_x*d_y ) % ( d * symmetry_sectors ) == 0 ? true : false;
						
						bool vanishes = condition1 and condition2;
						
						if( rx == 0 and ry == 0 and !vanishes ){
							statesInSector_basisB.push_back(state);
						}
					}
				}
				
				map_basisB.resize( basisB.symmetryGroupInverse.size() );
				for(uint index=0; index<basisB.symmetryGroupInverse.size(); index++){
					map_basisB[ index ] = -1;
				}
				for(uint index=0; index<statesInSector_basisB.size(); index++){
					// The index will be -1 unless the group of states takes part in the game
					map_basisB[ statesInSector_basisB[index] ] = index;
				}
										
				// 3) Compute the matrix elements matrix
				std::vector<T> list;
				list.reserve( statesInSector[symmetrySectorGS].size()*symmetry_sectors );

				int percentage = 0, new_percentage;
							
				for( uint initialState = 0; initialState<statesInSector[symmetrySectorGS].size(); initialState++ ){
					new_percentage = (int)((double)(initialState) / statesInSector[symmetrySectorGS].size() * 100);
					if( new_percentage != percentage ){
						percentage = new_percentage;
						//progress_bar( percentage );
					}
					
					// Fix an initial state within the symmetry sector (the reference state)
					int initialStateIndex = fockSpace.symmetryGroupInverse[ statesInSector[symmetrySectorGS][initialState] ][0];
					
					// Make a copy of the reference vector
					std::vector<int> configuration = fockSpace.unsymmetrized_focks[initialStateIndex];
					std::vector<int> rotated_final_configurationA(NA);
					std::vector<int> rotated_final_configurationB(N-NA);
					/*
					std::cout << "Reference state number: " << initialState << "\n";
					std::cout << "Number of states connected to it by symmetry operations: " << fockSpace.symmetryGroupInverse[ statesInSector[symmetrySectorGS][initialState] ].size() << "\n";
					std::vector<int> extended( squareDimension, 0 );
					for(auto site : configuration){
						extended[site] += 1;
					}
					for(int j=0; j<ny; j++){
						std::cout << "\t";
						for(int i=0; i<nx; i++){
							std::cout << extended[ fockSpace.lattice2array(i,j) ] << " ";
						}
						std::cout << "\n";
					}
					std::cout << "\n";
					//*/

					// Find the configurations FA, FB  in which we can split the configuration Bref
					std::vector<std::pair<std::vector<int>, std::vector<int>>> fock_biparition = fockBipartititonGenerate(configuration, NA, basisA);
					size_t Z = fock_biparition.size();
									
					// Loop to fill in the matrix elements				
					for(size_t index=0; index<Z; index++){
						// Find the reference states of the fockA and its distance from it
						double hash_A = basisA.tag(	fock_biparition[index].first );
						int state_A = basisA.tagSearch( hash_A );
						int state_A_group = basisA.symmetryGroup[ state_A ];
						int finalStateA = map_basisA[state_A_group];

						if( finalStateA != -1 ){							
							// Find the reference states of the fockB and its distance from it
							double hash_B = basisB.tag(	fock_biparition[index].second );
							int state_B = basisB.tagSearch( hash_B );
							int state_B_group = basisB.symmetryGroup[ state_B ];
							int finalStateB = map_basisB[state_B_group];
							
							if( finalStateB != -1 ){
								// Pre-store the relevant symmetry-subspace sizes
								size_t d = fockSpace.symmetryGroupInverse[ statesInSector[symmetrySectorGS][initialState] ].size();
								size_t dA = basisA.symmetryGroupInverse[ state_A_group ].size();
								size_t dB = basisB.symmetryGroupInverse[ state_B_group ].size();

								int dAx = basisA.symmetryGroupPeriods[state_A_group].dx;
								int dAy = basisA.symmetryGroupPeriods[state_A_group].dy;

								int dBx = basisB.symmetryGroupPeriods[state_B_group].dx;
								int dBy = basisB.symmetryGroupPeriods[state_B_group].dy;

								std::complex<double> total = 0;

								if( dAx*dAy == dA and dBx*dBy == dB){
									int mFA = basisA.distanceFromReference[state_A].first;
									int nFA = basisA.distanceFromReference[state_A].second;

									int mFB = basisB.distanceFromReference[state_B].first;
									int nFB = basisB.distanceFromReference[state_B].second;

									// Compute the x phase-factor								
									std::complex<double> sum_x = 0;
									for(int m=0; m<nx/magnetic_translation; m++){
										for(int mA=0; mA<nx/magnetic_translation; mA++){
											for(int mB=0; mB<nx/magnetic_translation; mB++){
												if( 	( m+mFA ) % ( basisA.symmetryGroupPeriods[state_A_group].dx ) == mA % ( basisA.symmetryGroupPeriods[state_A_group].dx ) and 
														( m+mFB ) % ( basisB.symmetryGroupPeriods[state_B_group].dx ) == mB % ( basisB.symmetryGroupPeriods[state_B_group].dx ) ){
													sum_x += std::exp( 1.i * ( kxA * ( m - mA ) + kxB * ( m - mB ) ) );
												}
											}
										}
									}
									
									// Compute the y phase-factor
									std::complex<double> sum_y = 0;
									for(int n=0; n<ny; n++){
										for(int nA=0; nA<ny; nA++){
											for(int nB=0; nB<ny; nB++){
												if( 	( n+nFA ) % ( basisA.symmetryGroupPeriods[state_A_group].dy ) == nA % ( basisA.symmetryGroupPeriods[state_A_group].dy ) and 
														( n+nFB ) % ( basisB.symmetryGroupPeriods[state_B_group].dy ) == nB % ( basisB.symmetryGroupPeriods[state_B_group].dy )){
													sum_y += std::exp( 1.i * ( kyA * ( n - nA ) + kyB * ( n - nB ) ) );
												}
											}
										}
									}
									
									// Compute the matrix element and add it to the list
									total = sum_x * sum_y;
								}
								else{
									for(int m=0; m<nx/magnetic_translation; m++){
										for(int n=0; n<ny; n++){
											std::complex<double> GammaA = 0, GammaB = 0;

											int finalStateA_referenceIndex = basisA.symmetryGroupInverse[ state_A_group ][0];
											int finalStateB_referenceIndex = basisB.symmetryGroupInverse[ state_B_group ][0];

											for(int mA=0; mA<nx/magnetic_translation; mA++){
												for(int nA=0; nA<ny; nA++){
													for(uint elem=0; elem<NA; elem++){
														int tmp_site_flattened = basisA.unsymmetrized_focks[finalStateA_referenceIndex][elem];

														std::pair<int,int> tmp_xy = basisA.array2lattice( tmp_site_flattened );
														tmp_xy = basisA.Umn(tmp_xy, mA-m, nA-n);

														rotated_final_configurationA[elem] = basisA.lattice2array(tmp_xy);
													}

													if( basisA.tagSearch( basisA.tag( rotated_final_configurationA ) ) == state_A ){
														GammaA += std::exp( 1.i * ( kxA * (m-mA) + kyA * (n-nA) ));
													}

												}
											}

											for(int mB=0; mB<nx/magnetic_translation; mB++){
												for(int nB=0; nB<ny; nB++){
													for(uint elem=0; elem<N-NA; elem++){
														int tmp_site_flattened = basisB.unsymmetrized_focks[finalStateB_referenceIndex][elem];

														std::pair<int,int> tmp_xy = basisB.array2lattice( tmp_site_flattened );
														tmp_xy = basisB.Umn(tmp_xy, mB-m, nB-n);

														rotated_final_configurationB[elem] = basisB.lattice2array(tmp_xy);
													}

													if( basisB.tagSearch( basisB.tag( rotated_final_configurationB ) ) == state_B ){
														GammaB += std::exp( 1.i * ( kxB * (m-mB) + kyB * (n-nB) ));
													}

												}
											}

											total += GammaA * GammaB;
										}
									}
								}
							
								if( std::abs(total) > 1.e-12 ){			
									// Compute the matrix element and add it to the list
									std::complex<double> matrix_element = std::sqrt( (double)(d * dA * dB) ) / ( std::sqrt((double)Z) * std::pow(symmetry_sectors, 3) ) * total;
									list.push_back( T( finalStateA, finalStateB, matrix_element * ground_states[k][initialState] ) );
								}
							}
						}
					}
				}
				
				Eigen::SparseMatrix<std::complex<double>, Eigen::ColMajor> P(statesInSector_basisA.size(), statesInSector_basisB.size());
				P.setFromTriplets(list.begin(), list.end());
				
				Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor> tmp_P = P * P.adjoint() / ground_state_momentum_sectors.size();
				Q += tmp_P;				
			}
			
			return Q;
		}

		void torus::convertEigenMatrixToPetsc(Mat *PetscMat, Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> &EigenMat){
			std::cout << "\tConverting the " << EigenMat.rows() << "x" << EigenMat.cols() << " reduced density matrix to a PETSc object... ";
			fflush(stdout);

			PetscInt size = EigenMat.rows();
			
			PetscInt *nz;
			nz = (PetscInt*)malloc(EigenMat.rows() * sizeof(PetscInt));		
		
			for(uint s=0; s<EigenMat.rows(); s++){				
				Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor>::InnerIterator it(EigenMat, s);
				
				int nonZeroCount = 0;
				for(; it; ++it){
					++nonZeroCount;
				}
				
				nz[s] = nonZeroCount;
			}
			
			PetscCallVoid( MatCreateSeqAIJ(PETSC_COMM_SELF, size, size, 0, nz, PetscMat) );

			for(int k = 0; k < EigenMat.outerSize(); ++k){
				for( Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor>::InnerIterator it(EigenMat, k); it; ++it ){
					MatSetValue(*PetscMat, it.row(), it.col(), it.value(), INSERT_VALUES);
				}
			}

			MatAssemblyBegin(*PetscMat, MAT_FINAL_ASSEMBLY);
			MatAssemblyEnd(*PetscMat, MAT_FINAL_ASSEMBLY);

			double sparsity = 0.;
			for(PetscInt s=0; s<size; s++){
				sparsity += (double)(nz[s]) / (size*size);
			}

			std::cout << "Done. Sparsity: " << sparsity << "\n";

			free(nz);

			return;
		}
				
		Eigen::VectorXd torus::particleEntanglementSpectrum(int NA, std::pair<int,int> momentum_sector, const std::vector<Eigen::VectorXcd> &ground_states, std::vector<std::pair<int, int>> &ground_state_momentum_sectors, int n_ev){
			
			Eigen::VectorXd entanglementEnergies;
			
			Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor> reducedDensityMatrix = reducedDensityMatrixConstruct(NA, momentum_sector, ground_states, ground_state_momentum_sectors);

			std::complex<double> trace = 0;
			for(int k=0; k<reducedDensityMatrix.outerSize(); k++){
				for(Eigen::SparseMatrix<std::complex<double>,Eigen::RowMajor>::InnerIterator it(reducedDensityMatrix,k); it; ++it){
					if(it.row() == it.col()){
						trace += it.value();
					}
				}
			}

			std::cout << "\t\tTr[rhoA] = " << trace << std::endl;

			if( reducedDensityMatrix.rows() > 1000 ){
				Mat reducedDensityMatrix_petsc;
				PetscInt size = reducedDensityMatrix.rows();
				
				convertEigenMatrixToPetsc(&reducedDensityMatrix_petsc, reducedDensityMatrix);

				// Diagonalize it
				std::cout << "\tDiagonalizing the " << size << "x" << size << " density matrix... ";
				fflush(stdout);

				// Solver
				EPS eps;
				EPSCreate(PETSC_COMM_SELF, &eps);
				
				EPSSetType(eps, EPSKRYLOVSCHUR);
				EPSSetOperators(eps, reducedDensityMatrix_petsc, PETSC_NULLPTR );
				EPSSetProblemType(eps, EPS_HEP);
				EPSSetWhichEigenpairs(eps, EPS_LARGEST_REAL);

				int nev = n_ev;
				int ncv = 5 * n_ev;
				int mpd = ncv;
				
				if( n_ev > size ){
					nev = (int)(size / 2.) + 1;
				}
				if( ncv > size ){
					ncv = nev + 1;
					mpd = ncv;
				}
				
				EPSSetDimensions(eps, nev, ncv, mpd);
				
				PetscReal tol = 1e-8;
				PetscInt max_it = 5000;
				EPSSetTolerances(eps, tol, max_it);

				auto time_start = std::chrono::high_resolution_clock::now();
				
				EPSSolve(eps);
				
				auto time_end = std::chrono::high_resolution_clock::now();
						
				std::chrono::duration<double> interval = time_end - time_start;

				PetscInt iterations;
				EPSGetIterationNumber(eps, &iterations);

				std::cout << "Done. Time taken  (solver converged after " << iterations << " iterations): " << interval.count() << " s\n";

				// Retrieve the results
				std::cout << "\tRetrieving the results... ";
				fflush(stdout);

				PetscScalar eval;
				Vec evec;
				VecCreateSeq(PETSC_COMM_SELF, size, &evec);

				PetscScalar *evecArray;
				evecArray = (PetscScalar*)malloc(size * sizeof(PetscScalar));			

				PetscInt nconv;
				EPSGetConverged(eps,&nconv);

				Eigen::VectorXd singularValues(nconv);
										
				for(int e=0; e<nconv; e++){
					EPSGetEigenpair(eps, e, &eval, PETSC_NULLPTR, evec, PETSC_NULLPTR);
					
					singularValues[e] = std::real( eval );
					
					if( std::imag( eval ) > 1.e-6 ){
						std::cout << "Something went terribly wrong\n";
						exit(1);
					}
				}

				// Destroy and finalize
				free(evecArray);
				MatDestroy(&reducedDensityMatrix_petsc);
				VecDestroy(&evec);
				EPSDestroy(&eps);
				
				std::cout << "Done\n";

				if( nconv < nev ){
					std::cout << "\n\n\tNot all the targeted eigenvalues converged to the prescribed tolerance...\t";
					std::cout << "\tTargeted eigenvalues: " << nev << "\n\t" << "Converged: " << nconv << "\n\n";
				}
				else{
					std::cout << "\tTargeted eigenvalues: " << nev << "\n\t" << "Converged: " << nconv << "\n\n";
				}
		
				// 5) Compute the entanglement spectrum
				entanglementEnergies.resize( singularValues.size() );
					
				for(uint s=0; s<singularValues.size(); s++){
					if( std::imag(singularValues[s]) > 1e-6 ){
						std::cout << "Something went wrong; imaginary singular value\n";
						exit(1);
					}
					entanglementEnergies[s] = - std::log( std::real(singularValues[s]) );
				}
			}
			else{
				std::cout << "\t\tDiagonalizing the " << reducedDensityMatrix.rows() << "x" << reducedDensityMatrix.rows() << " (dense) density matrix... ";
				fflush(stdout);

				auto start = std::chrono::high_resolution_clock::now(); 
			
				Eigen::MatrixXcd reducedDensityMatrix_eigen = Eigen::MatrixXcd(reducedDensityMatrix);
			
				Eigen::SelfAdjointEigenSolver< Eigen::MatrixXcd > eigs;
				eigs.compute(reducedDensityMatrix_eigen);
		
				// Retrieve results
				Eigen::VectorXd singularValues = eigs.eigenvalues();

				auto stop  = std::chrono::high_resolution_clock::now(); 
				auto duration = std::chrono::duration_cast<std::chrono::seconds>(stop - start);

				printf("Done. Time taken for diagonalizing for the reduced density matrix %ld s\n", duration.count());
							
				// Compute the entanglement spectrum
				entanglementEnergies.resize( singularValues.size() );
					
				for(uint s=0; s<singularValues.size(); s++){
					entanglementEnergies[s] = - std::log( singularValues[s] );
				}
			}

			double check = 0;
			for(auto e : entanglementEnergies){
				check += std::exp(-e);				
			}
			
			std::cout << "\t\tExp[-Det[HA]] = " << check << std::endl;

			return entanglementEnergies;
		}
		
		// Class declaration
		torus::torus(int numberOfParticles, int Nx, int Ny, int p0, int q0, int maxNumberOfParticlesPerSite, int n_evals) : 
								N(numberOfParticles), nx(Nx), ny(Ny), p(p0), magnetic_translation(q0), squareDimension(Nx * Ny), symmetry_sectors(nx*ny / q0), maxParticlesPerSite(maxNumberOfParticlesPerSite), numberOfEigenvalues(n_evals){

			alpha = (double)p0/(double)q0;

			// Generate the basis
			basis::basis b0(N, Nx, Ny, q0, maxNumberOfParticlesPerSite);
			fockSpace = b0;
			
			// Resize output energies and eigenvectors to adapt them to the lattice symmetry
			results.energyEigenvalues.resize(symmetry_sectors);
			results.eigenVectors.resize(symmetry_sectors);
			
			statesInSector.resize(symmetry_sectors);
			map.resize(symmetry_sectors);

			// Initialize PETSc and SLEPc
			PetscInitialize(NULL, NULL, PETSC_NULLPTR, PETSC_NULLPTR);
			SlepcInitialize(NULL, NULL, PETSC_NULLPTR, PETSC_NULLPTR);

			return;
		}

		// Destructor
		torus::~torus(){
			PetscFinalize();
			SlepcFinalize();
		}
}
