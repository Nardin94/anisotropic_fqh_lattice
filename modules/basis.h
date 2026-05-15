#ifndef BASIS_H
#define BASIS_H

namespace basis {
	class basis{
		private:	
			// Print or not?
			bool printInfo;
			
			// Progress bar
			void progress_bar(double percentage);
			
			// Private functions for building the basis vectors (occupations of lattice sites)
			void generateArrangements(std::vector<std::vector<int>>&particlePositions, std::vector<int>& arrangement, int pos, int count);
			
			// Prime functions for the tag function
			std::vector<double> prime_log;
			std::vector<int> SieveOfEratosthenes(int targetNumberOfPrimes);
			
			// Sorting
			void sort(std::vector<std::vector<int>> &particlePositions);
						
			// Intermidiate functions for the basis generation and its symmetry reduction
			std::vector<std::vector<int>> fockStatesGenerate();
			std::vector<std::vector<int>> symmetryFockStatesGenerate();
									
		public:
			// Parameters
			int N;
			int maxParticlesPerSite;
			int nx, ny, squareDimension;
			int symmetry_sectors, magnetic_translation;
			
			// Symmetry operations
			std::pair<int, int> Tx(const int i, const int j);
			std::pair<int, int> Tx(const std::pair<int,int> ij);
			std::pair<int, int> Ty(const int i, const int j);
			std::pair<int, int> Ty(const std::pair<int,int> ij);

			std::pair<int, int> invTx(const int i, const int j);
			std::pair<int, int> invTx(const std::pair<int,int> ij);
			std::pair<int, int> invTy(const int i, const int j);
			std::pair<int, int> invTy(const std::pair<int,int> ij);		

			int mod(int number, int period);
			std::pair<int, int> Umn(const int i, const int j, const int mx, const int my);
			std::pair<int, int> Umn(const std::pair<int,int> ij, const int mx, const int my);


			// Rectification: from vector to lattice and vice-versa
			int lattice2array(const int i, const int j);
			int lattice2array(const std::pair<int,int> &ij);
			
			std::pair<int, int> array2lattice(const int k);
			
			// Hashing and symmetry considerations
			std::vector<double> tags;
			
			struct vanishingConditions{
				int d;
				int dx, dy;
				
				bool extraSymmetry; // Additional 1D symmetry
				int px, py;
			};
			
			std::vector<std::vector<int>> symmetryGroupInverse;		
			std::vector<vanishingConditions> symmetryGroupPeriods;
			std::vector<int> symmetryGroup;
			
			std::vector< std::vector<double> > equivalentStatesTags;
			std::vector<std::pair<int, int>> distanceFromReference;

			double tag_fromConfiguration(const std::vector<int> &configuration);
			double tag(const std::vector<int> &occupiedSites);
			int tagSearch(double tag);

			// The bases
			std::vector<std::vector<int>> unsymmetrized_focks;
			std::vector<std::vector<int>> symmetry_connected_focks;			
						
			// Class declaration
			basis();
			basis(int numberOfParticles, int Nx, int Ny, int q, int maxNumberOfParticlesPerSite, bool printingInfos = true);
			
			// Overloading the assignment operator
			basis& operator=(const basis& basisObject);
	};
}

#endif
