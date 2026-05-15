#include <iostream>
#include <cmath>
#include <vector>

#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <Eigen/SparseCore>
#include <Eigen/Eigenvalues>

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#include <omp.h> 

#include "./modules/basis.h"
#include "./modules/lattice.h"

using namespace std::complex_literals;

#define numberOfEigenvalues 8

#define N 5
#define maxOrbitalOccupation 1

#define Nx 10
#define Ny 5

#define p 1
#define q 5
double alpha = (double)p / (double)q;

void outputInizialization(){
	FILE *fp;
	char fileName[256];

	struct stat st = {0};	

	sprintf(fileName, "../output");
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d", N, Nx, Ny, p, q);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}
	
	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/Densities", N, Nx, Ny, p, q);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/DensityDensityCorrelationFunctions", N, Nx, Ny, p, q);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}	

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/DensityDensityCorrelationFunctionsFourierTransforms", N, Nx, Ny, p, q);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}		

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/twoPointCorrelationFunctions", N, Nx, Ny, p, q);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/MomentumSpaceFourPointCorrelationFunctions", N, Nx, Ny, p, q);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/Spectrum", N, Nx, Ny, p, q);
	fp = fopen(fileName, "w");
	fclose(fp);
		
	return;
}

void saveEnergies(double Jx, double Jy, double Uinteraction, double Uanisotropy_X, double Uanisotropy_Y, double theta_x, double theta_y, std::vector<Eigen::VectorXd> &E, int GSSymmetrySector, double EGS){
	char fileName[256];
	FILE *fp;	

		sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/Spectrum", N, Nx, Ny, p, q);
		fp = fopen(fileName, "a+");

		for(uint symmetry_sector=0; symmetry_sector<E.size(); symmetry_sector++){
			int ty = symmetry_sector % Ny;
			int tx = (symmetry_sector - ty)/Ny;
			
			int gs_ty = GSSymmetrySector % Ny;
			int gs_tx = (GSSymmetrySector - gs_ty)/Ny;	
						
			for(uint i=0; i<E[symmetry_sector].size(); i++){
				fprintf(fp, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%d\t%d\t%d\t%d\t%d\t%.20lf\t%.20lf\n", Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, theta_x, theta_y, i, gs_tx, gs_ty, tx, ty, E[symmetry_sector][i], E[symmetry_sector][i]-EGS);
			}
		}
		fprintf(fp, "\n");
		
		fclose(fp);
		
	return;
}

std::pair<int, double> min(const std::vector<double> &v){
	
	int index = 0;
	double value = v[index];
	
	for(uint i=1; i<v.size(); i++){
		if( v[i] < value ){
			index = i;
			value = v[i];
		}
	}
	
	return std::make_pair(index, value);
}

std::pair<int, int> firstExcitedFind( std::vector<Eigen::VectorXd> &spectrum, int GSSymmetrySector ){
	
	std::vector<double> v( spectrum.size() );
	
	for(uint symm_sect=0; symm_sect<spectrum.size(); symm_sect++){
		if( symm_sect != GSSymmetrySector ){
			v[symm_sect] = spectrum[symm_sect][0];
		}
		else{
			v[symm_sect] = spectrum[symm_sect][1];
		}
	}
	
	int tmp_symm_sect = 0;
	double tmp_energy = v[tmp_symm_sect];
	
	for(uint symm_sect=1; symm_sect<spectrum.size(); symm_sect++){
		if( v[symm_sect] < tmp_energy ){
			tmp_symm_sect = symm_sect;
			tmp_energy = v[symm_sect];
		}
	}
	
	if( tmp_symm_sect != GSSymmetrySector ){
		return std::make_pair(tmp_symm_sect, 0);	
	}
	return std::make_pair(tmp_symm_sect, 1);
}

void saveDensities( double Jx, double Jy, double U, double ux, double uy, Eigen::MatrixXd &gs_density, Eigen::MatrixXd &firstExcited_density ){
	char fileName[256];
	FILE *fp;	
	
		sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/Densities/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, Jx, Jy, U, ux, uy);
		fp = fopen(fileName, "w");
		
		for(uint i=0; i<Nx; i++){			
			for(uint j=0; j<Ny; j++){
				fprintf(fp, "%d\t%d\t%lf\t%lf\n",i, j, gs_density(i, j), firstExcited_density(i, j));
			}
			fprintf(fp, "\n");
		}
		
		fclose(fp);
			
	return;
}

void saveCorrelationFunctions( double Jx, double Jy, double U, double ux, double uy, Eigen::MatrixXd &gs_densityDensityCF, Eigen::MatrixXd &firstExcited_densityDensityCF ){
	char fileName[256];
	FILE *fp;	
	
		sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/DensityDensityCorrelationFunctions/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, Jx, Jy, U, ux, uy);
		fp = fopen(fileName, "w");
		
		for(uint i=0; i<Nx; i++){			
			for(uint j=0; j<Ny; j++){
				fprintf(fp, "%d\t%d\t%lf\t%lf\n",i, j, gs_densityDensityCF(i, j), firstExcited_densityDensityCF(i, j));
			}
			fprintf(fp, "\n");
		}
		
		fclose(fp);
	
	return;
}

void saveMomentumSpaceCorrelationFunctions( double Jx, double Jy, double U, double ux, double uy, Eigen::MatrixXcd &groundState_momentumSpace_correlationFunction, Eigen::MatrixXcd &excited_momentumSpace_correlationFunction){
	char fileName[256];
	FILE *fp;	
	
	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/MomentumSpaceFourPointCorrelationFunctions/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, Jx, Jy, U, ux, uy);
	fp = fopen(fileName, "w");

	for(uint m1=0; m1<Nx*Ny/q; m1++){
		for(uint m2=0; m2<Nx*Ny/q; m2++){
			std::complex<double> z1 = groundState_momentumSpace_correlationFunction(m1, m2);
			std::complex<double> z2 = excited_momentumSpace_correlationFunction(m1, m2);

			fprintf(fp, "%d\t%d\t%.10lf\t%.10lf\t%.10lf\t%.10lf\n", m1, m2, std::real(z1), std::imag(z1), std::real(z2), std::imag(z2) );
		}
		fprintf(fp, "\n");
	}
	
	fclose(fp);
	
	return;
}

void saveCorrelationFunctionsFourierTransform( double Jx, double Jy, double U, double ux, double uy, Eigen::MatrixXcd &gs_densityDensityCF_FT, Eigen::MatrixXcd &firstExcited_densityDensityCF_FT ){
	char fileName[256];
	FILE *fp;	
	
		sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/DensityDensityCorrelationFunctionsFourierTransforms/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, Jx, Jy, U, ux, uy);
		fp = fopen(fileName, "w");
		
		for(uint i=0; i<Nx; i++){
			for(uint j=0; j<Ny; j++){
				fprintf(fp, "%d\t%d\t%lf\t%lf\t%lf\t%lf\n",i, j, std::real(gs_densityDensityCF_FT(i, j)), std::imag(gs_densityDensityCF_FT(i, j)), std::real(firstExcited_densityDensityCF_FT(i, j)), std::imag(firstExcited_densityDensityCF_FT(i, j)));
			}
			fprintf(fp, "\n");
		}
		
		fclose(fp);
	
	return;
}

void saveTwoPointGreenFunctions( double Jx, double Jy, double U, double ux, double uy, Eigen::MatrixXcd &gs_twoPointCF, Eigen::MatrixXcd &firstExcited_twoPointCF ){
	char fileName[256];
	FILE *fp;	
	
		sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/twoPointCorrelationFunctions/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, Jx, Jy, U, ux, uy);
		fp = fopen(fileName, "w");
		
		for(uint i=0; i<Nx; i++){			
			for(uint j=0; j<Ny; j++){
				fprintf(fp, "%d\t%d\t%lf\t%lf\t%lf\t%lf\n",i, j, std::real(gs_twoPointCF(i, j)), std::imag(gs_twoPointCF(i, j)), std::real(firstExcited_twoPointCF(i, j)), std::imag(firstExcited_twoPointCF(i, j)));
			}
			fprintf(fp, "\n");
		}
		
		fclose(fp);
	
	return;
}

void saveProjectors( double Jx, double Jy, double Uinteraction, double Uanisotropy_X, double Uanisotropy_Y, double groundState_projector_ev, double firstExcited_projector_ev){
	char fileName[256];
	FILE *fp;	

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/Projectors", N, Nx, Ny, p, q);
	fp = fopen(fileName, "a+");

	fprintf(fp, "%lf\t%lf\t%lf\t%lf\t%lf\t%.20lf\t%.20lf\n", Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, groundState_projector_ev, firstExcited_projector_ev);	
	fclose(fp);
		
	return;
}

void particleEntanglementSpectrumDirectoryInitialization( double Jx, double Jy, double U, double ux, double uy, int NA ){
	char fileName[256];
	FILE *fp;	

	struct stat st = {0};
	
	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/ParticleEntanglementSpectrum_NA=%d", N, Nx, Ny, p, q, NA);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}		

	
	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/ParticleEntanglementSpectrum_NA=%d/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, NA, Jx, Jy, U, ux, uy);
	fp = fopen(fileName, "w");
		
	fclose(fp);

	return;
}

void particleEntanglementSpectrumSave( double Jx, double Jy, double U, double ux, double uy, int NA, int tx, int ty, Eigen::VectorXd &entanglementEnergies ){
	char fileName[256];
	FILE *fp;	
	
	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/ParticleEntanglementSpectrum_NA=%d/Jx=%g_Jy=%g_U=%g_ux=%g_uy=%g", N, Nx, Ny, p, q, NA, Jx, Jy, U, ux, uy);
	fp = fopen(fileName, "a+");
				
	for(uint e=0; e<entanglementEnergies.size(); e++){
		fprintf(fp, "%d\t%d\t%d\t%lf\n", e, tx, ty, entanglementEnergies[e]);
	}
	fprintf(fp, "\n");
		
	fclose(fp);

	return;
}


void saveLowestBand(double Jx, double Jy, Eigen::Tensor<std::complex<double>, 4> &lowestSingleParticleBand){
	FILE *fp;
	char fileName[256];

	struct stat st = {0};

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/LowestSingleParticleBand_Jx=%g_Jy=%g/", N, Nx, Ny, p, q, Jx, Jy);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}

	for(uint tx=0; tx<Nx/q; tx++){
		for(uint ty=0; ty<Ny; ty++){
			sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/LowestSingleParticleBand_Jx=%g_Jy=%g/tx=%d_ty=%d", N, Nx, Ny, p, q, Jx, Jy, tx, ty);
			fp = fopen(fileName, "w");

			for(uint x=0; x<Nx; x++){
				for(uint y=0; y<Ny; y++){
					std::complex<double> psi = lowestSingleParticleBand(tx,ty,x,y);
					fprintf(fp, "%d\t%d\t%.10lf\t%.10lf\n", x, y, std::real(psi), std::imag(psi));
				}
				fprintf(fp, "\n");
			}

			fclose(fp);
		}
	}

	return;
}
			
void saveWannierLowestBand(double Jx, double Jy, Eigen::Tensor<std::complex<double>, 3>  &lowestWannierBand){
	FILE *fp;
	char fileName[256];

	struct stat st = {0};

	sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/LowestSingleParticleWannierOrbitals_Jx=%g_Jy=%g/", N, Nx, Ny, p, q, Jx, Jy);
	if(stat(fileName, &st) == -1){
		mkdir(fileName, 0700);
	}

	for(uint m=0; m<Nx*Ny/q; m++){
		sprintf(fileName, "../output/N=%d_Nx=%d_Ny=%d_p=%d_q=%d/LowestSingleParticleWannierOrbitals_Jx=%g_Jy=%g/m=%d", N, Nx, Ny, p, q, Jx, Jy, m);
		fp = fopen(fileName, "w");

		for(uint x=0; x<Nx; x++){
			for(uint y=0; y<Ny; y++){
				fprintf(fp, "%d\t%d\t%.10lf\t%.10lf\n", x, y, std::real(lowestWannierBand(m,x,y)), std::imag(lowestWannierBand(m,x,y)));
			}
			fprintf(fp, "\n");
		}

		fclose(fp);
	}

	return;
}

int main(){
	if( p*Nx % q != 0 ){
		std::cout << "Size is not compatible with flux: Hamiltonian would not be periodic\n";
		exit(1);
	}
	if( p*Ny % q != 0 ){
		std::cout << "Size is not compatible with flux: translation operators would not be periodic\n";
		std::cout << "Do you want to continue? (y/n): ";
		
		char flag;
		std::cin >> flag;
		while( true ){
			if( flag == 'y'){
				break;
			}
			else if(flag == 'n' ){
				exit(1);
			}
			else{
				std::cout << "Invalid decision. Do you want to continue? (y/n): ";
				std::cin >> flag;
			}
		}
	}
		
	double theta_x = 0.;
	double theta_y = 0.;
	
	outputInizialization();
		
	lattice::torus solver(N, Nx, Ny, p, q, maxOrbitalOccupation, numberOfEigenvalues);


	double th=0;
	double t=1;
	//for(double th=-0.8; th<0.8001; th+= 0.064){
		double Jx = std::sqrt(2) * std::cos( M_PI/4. * (1. + th) );
		double Jy = std::sqrt(2) * std::sin( M_PI/4. * (1. + th) );

		//for(double t=0.; t<1.001; t+=0.04){
			double Uinteraction = 10. * (1. - t); 
			double Uanisotropy_X = 0.;//10. * t;	
			double Uanisotropy_Y = 100. * t;
							
			std::vector<double> symmetrySectorGroundStateEnergy;
			symmetrySectorGroundStateEnergy.reserve(Nx*Ny/q);
				
			for(uint tx=0; tx<Nx/q; tx++){
				for(uint ty=0; ty<Ny; ty++){
					std::pair<int,int> magneticTranslationsEigenvalues = std::make_pair(tx, ty);
					Eigen::VectorXd energies = solver.singleDiagonalization(magneticTranslationsEigenvalues, Jx, Jy, theta_x, theta_y, Uinteraction, Uanisotropy_X, Uanisotropy_Y);
						
					symmetrySectorGroundStateEnergy.push_back( energies[0] );
				}
			}
				
			std::vector<Eigen::VectorXd> spectrum = solver.results.energyEigenvalues;
				
			std::pair<int, double> gs_info = min( symmetrySectorGroundStateEnergy );
			std::pair<int, int> firstExcited_info = firstExcitedFind( spectrum, gs_info.first );
						
			// Save the spectrum	
			std::cout << "Saving the spectrum... ";
			fflush(stdout);
			saveEnergies(Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, theta_x, theta_y, spectrum, gs_info.first, gs_info.second);
			std::cout << "Done\n\n";
				
			// Compute and save the ground and first excited densities
			std::cout << "Computing the density... ";
			fflush(stdout);
			int gs_ty = gs_info.first % Ny;
			int gs_tx = (gs_info.first - gs_ty)/Ny;
			std::pair<int, int> gs_momentum = std::make_pair(gs_tx, gs_ty);
			Eigen::MatrixXd gs_density = solver.density_compute( solver.results.eigenVectors[gs_info.first].col(0), gs_momentum);

			int fe_ty = firstExcited_info.first % Ny;
			int fe_tx = (firstExcited_info.first - fe_ty)/Ny;				
			std::pair<int, int> firstExcited_momentum = std::make_pair(fe_tx, fe_ty);
			Eigen::MatrixXd firstExcited_density = solver.density_compute( solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second),  firstExcited_momentum);
			std::cout << "Done\n";

			std::cout << "Saving it... ";
			fflush(stdout);					
			saveDensities( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, gs_density, firstExcited_density );
			std::cout << "Done\n\n";

			// Compute and save the ground and first excited density-density correlation functions (normal ordered)
			/*
			std::cout << "Computing the density density correlation functions... ";
			fflush(stdout);			
			Eigen::MatrixXd gs_densityDensityCF = solver.densityDensityCorrelationFunction_compute( solver.results.eigenVectors[gs_info.first].col(0), gs_momentum);

			Eigen::MatrixXd firstExcited_densityDensityCF = solver.densityDensityCorrelationFunction_compute( solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second),  firstExcited_momentum);
			std::cout << "Done\n";

			std::cout << "Saving it... ";
			fflush(stdout);
			saveCorrelationFunctions( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, gs_densityDensityCF, firstExcited_densityDensityCF );
			std::cout << "Done\n\n";
			//*/

			/*
			std::cout << "Fourier transforming it... ";
			fflush(stdout);

			Eigen::MatrixXcd gs_densityDensityCF_FT(Nx, Ny);
			Eigen::MatrixXcd firstExcited_densityDensityCF_FT(Nx, Ny);

			for(int kx=0; kx<Nx; kx++){
				for(int ky=0; ky<Ny; ky++){
					gs_densityDensityCF_FT(kx,ky)=0;
					firstExcited_densityDensityCF_FT(kx,ky)=0;

					for(int i=0; i<Nx; i++){
						for(int j=0; j<Ny; j++){
							gs_densityDensityCF_FT(kx,ky) += std::exp(1i * (2.*M_PI/Nx*kx * i + 2.*M_PI/Ny*ky * j)) * gs_densityDensityCF(i, j);
							firstExcited_densityDensityCF_FT(kx,ky) += std::exp(1i * (2.*M_PI/Nx*kx * i + 2.*M_PI/Ny*ky * j)) * firstExcited_densityDensityCF(i, j);
						}
					}
					gs_densityDensityCF_FT(kx,ky) /= (Nx*Ny);
					firstExcited_densityDensityCF_FT(kx,ky) /= (Nx*Ny);
				}
			}

			std::cout << "Done\n";

			std::cout << "Saving it... ";
			fflush(stdout);
			saveCorrelationFunctionsFourierTransform( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, gs_densityDensityCF_FT, firstExcited_densityDensityCF_FT );
			std::cout << "Done\n\n";
			//*/
			
			// Compute and save the two-point Green's function
			/*
			std::cout << "Computing the two-point function... ";
			fflush(stdout);			
			Eigen::MatrixXcd gs_twoPointCF = solver.twoPointGreenFunction_compute( solver.results.eigenVectors[gs_info.first].col(0), gs_momentum);
			
			Eigen::MatrixXcd firstExcited_twoPointCF = solver.twoPointGreenFunction_compute( solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second),  firstExcited_momentum);
			std::cout << "Done\n";

			std::cout << "Saving it... ";
			fflush(stdout);
			saveTwoPointGreenFunctions( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, gs_twoPointCF, firstExcited_twoPointCF );
			std::cout << "Done\n\n";
			//*/

			//*
			// Compute and save the particle entanglement spectrum
			if( N % 2 == 0 ){
				int NA = (int)(0.5*N);
				particleEntanglementSpectrumDirectoryInitialization(Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, NA);

				std::cout << "Computing the particle entanglement spectrum at NA = " << NA << "...\n";

				std::vector<Eigen::VectorXcd> ground_states(2);
				ground_states[0] = solver.results.eigenVectors[gs_info.first].col(0);
				ground_states[1] = solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second);

				std::vector<std::pair<int, int>> ground_state_momentum_sectors(2);
				ground_state_momentum_sectors[0] = gs_momentum;
				ground_state_momentum_sectors[1] = firstExcited_momentum;

				for(int tx=0; tx<Nx/q; tx++){
					for(int ty=0; ty<Ny; ty++){
						std::cout << "\tMomentum sector: (" << tx << ", " << ty << ")\n";
						std::pair<int,int> momentum_sector = std::make_pair(tx, ty);
						Eigen::VectorXd entanglementEnergies = solver.particleEntanglementSpectrum(NA, momentum_sector, ground_states, ground_state_momentum_sectors, 25);		
							
						particleEntanglementSpectrumSave( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, NA, tx, ty, entanglementEnergies );
					}
				}
			}
			else{
				std::vector<Eigen::VectorXcd> ground_states(2);
				ground_states[0] = solver.results.eigenVectors[gs_info.first].col(0);
				ground_states[1] = solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second);

				std::vector<std::pair<int, int>> ground_state_momentum_sectors(2);
				ground_state_momentum_sectors[0] = gs_momentum;
				ground_state_momentum_sectors[1] = firstExcited_momentum;

				// Compute the pes at (N-1)/2
				int NA = (int)(0.5*(N-1));
				particleEntanglementSpectrumDirectoryInitialization(Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, NA);

				std::cout << "Computing the particle entanglement spectrum at NA = " << NA << "...\n";

				for(int tx=0; tx<Nx/q; tx++){
					for(int ty=0; ty<Ny; ty++){
						std::cout << "\tMomentum sector: (" << tx << ", " << ty << ")\n";
						std::pair<int,int> momentum_sector = std::make_pair(tx, ty);
						Eigen::VectorXd entanglementEnergies = solver.particleEntanglementSpectrum(NA, momentum_sector, ground_states, ground_state_momentum_sectors, 25);		
							
						particleEntanglementSpectrumSave( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, NA, tx, ty, entanglementEnergies );
					}
				}
				
				
				NA = (int)(0.5*(N+1));
				particleEntanglementSpectrumDirectoryInitialization(Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, NA);

				std::cout << "Computing the particle entanglement spectrum at NA = " << NA << "...\n";

				for(int tx=0; tx<Nx/q; tx++){
					for(int ty=0; ty<Ny; ty++){
						std::cout << "\tMomentum sector: (" << tx << ", " << ty << ")\n";
						std::pair<int,int> momentum_sector = std::make_pair(tx, ty);
						Eigen::VectorXd entanglementEnergies = solver.particleEntanglementSpectrum(NA, momentum_sector, ground_states, ground_state_momentum_sectors, 25);		
							
						particleEntanglementSpectrumSave( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, NA, tx, ty, entanglementEnergies );
					}
				}								
			}

			std::cout << "Done\n\n";
			//*/

			// Compute and save the projector of the ground state on the lowest single particle band
			//*
			std::cout << "Computing the expectation value of the projector onto the lowest single particle band...\n";
			std::cout << "\tGround state...\n";
			double groundState_projector_ev = solver.lowestBandProjector( solver.results.eigenVectors[gs_info.first].col(0), gs_momentum );
			printf("\tP(gs) = %.3lf\n", groundState_projector_ev);

			std::cout << "\n\tFirst excited state...\n";
			double firstExcited_projector_ev = solver.lowestBandProjector( solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second),  firstExcited_momentum );
			printf("\tP(exc) = %.3lf\n", firstExcited_projector_ev);

			std::cout << "Saving... ";
			fflush(stdout);

			saveProjectors(Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, groundState_projector_ev, firstExcited_projector_ev);

			std::cout << "Done\n\n";
			//*/

			// Compute and save the momentum-space two-point correlation function
			/*
			if( std::abs(t) < 1.e-6 or std::abs(t-1.) < 1.e-6 ){
				std::cout << "Computing and saving the lowest single particle band...\n";
				Eigen::Tensor<std::complex<double>, 4> lowestSingleParticleBand = solver.get_lowestSingleParticleBand();
				saveLowestBand(Jx, Jy, lowestSingleParticleBand);

				std::cout << "Saving the Wannier orbitals... ";
				Eigen::Tensor<std::complex<double>, 3> lowestWannierBand = solver.get_lowestSingleParticleBand_WannierOrbitals();
				saveWannierLowestBand(Jx, Jy, lowestWannierBand);

				std::cout << "Done\n";


				std::cout << "Computing the expectation value of the projector onto the lowest single particle band...\n";
				std::cout << "\tGround state...\n";
				Eigen::MatrixXcd groundState_momentumSpace_correlationFunction = solver.fourPointGreenFunction_momentumSpace_compute( solver.results.eigenVectors[gs_info.first].col(0), gs_momentum );

				std::cout << "\n\tFirst excited state...\n";
				Eigen::MatrixXcd excited_momentumSpace_correlationFunction = solver.fourPointGreenFunction_momentumSpace_compute( solver.results.eigenVectors[firstExcited_info.first].col(firstExcited_info.second),  firstExcited_momentum );

				std::cout << "\nSaving... ";
				fflush(stdout);
				saveMomentumSpaceCorrelationFunctions( Jx, Jy, Uinteraction, Uanisotropy_X, Uanisotropy_Y, groundState_momentumSpace_correlationFunction, excited_momentumSpace_correlationFunction);

				std::cout << "Done\n\n";
			}
			//*/
		//}

	//}

	return 0;
}
