#include <vector>
#include <boost/math/special_functions/lambert_w.hpp>
#include <boost/math/special_functions/binomial.hpp>
#include <Eigen/Dense>
#include <numeric>
#include <algorithm>
#include <unordered_set>

#include "basis.h"

namespace basis{
	// Members of the basis::basis class
		// Private
		
		// Rectification
		int basis::lattice2array(const int i, const int j){
			return i * ny + j;
		}

		int basis::lattice2array(const std::pair<int,int> &ij){
			return ij.first * ny + ij.second;
		}
		
		std::pair<int, int> basis::array2lattice(const int k){
			int j = k % ny;
			int i = (k - j) / ny;
			
			return std::make_pair(i, j);
		}


		// Symmetry operations
		std::pair<int, int> basis::Tx(const int i, const int j){
			return std::make_pair( (i+magnetic_translation)%nx, j );
		}

		std::pair<int, int> basis::Tx(const std::pair<int,int> ij){
			return std::make_pair( (ij.first+magnetic_translation)%nx, ij.second );
		}
		
		std::pair<int, int> basis::Ty(const int i, const int j){
			return std::make_pair( i, (j+1)%ny );
		}
		
		std::pair<int, int> basis::Ty(const std::pair<int,int> ij){
			return std::make_pair( ij.first, (ij.second+1)%ny );
		}


		std::pair<int, int> basis::invTx(const int i, const int j){
			return std::make_pair( (i+nx-magnetic_translation)%nx, j );
		}

		std::pair<int, int> basis::invTx(const std::pair<int,int> ij){
			return std::make_pair( (ij.first+nx-magnetic_translation)%nx, ij.second );
		}

		std::pair<int, int> basis::invTy(const int i, const int j){
			return std::make_pair( i, (j+ny-1)%ny );
		}

		std::pair<int, int> basis::invTy(const std::pair<int,int> ij){
			return std::make_pair( ij.first, (ij.second+ny-1)%ny );
		}	


		int basis::mod(int number, const int period){
			return ((number %= period) < 0) ? number+period : number;
		}

		std::pair<int, int> basis::Umn(const int i, const int j, const int mx, const int my){
			return std::make_pair( mod(i+mx*magnetic_translation, nx), mod(j+my,ny) );
		}

		std::pair<int, int> basis::Umn(const std::pair<int,int> ij, const int mx, const int my){
			return std::make_pair( mod(ij.first+mx*magnetic_translation, nx), mod(ij.second+my,ny) );
		}


		// Basis construction
		void basis::generateArrangements(std::vector<std::vector<int>>&particlePositions, std::vector<int>& arrangement, int pos, int count){
			if(pos == squareDimension){
				// All boxes have been filled
				if(count == N){
					// We have used all the objects
					std::vector<int> configuration(N);
					
					int n = 0;
					for(uint site=0; site<squareDimension; site++){
						if( arrangement[site] > 0 ){
							for(int rep=0; rep<arrangement[site]; rep++){
								configuration[n++] = site;
							}
						}
					}
					
					if( n != N ){
						std::cout << "Counting error!\n";
						exit(1);
					}
					
					particlePositions.push_back( configuration );
				}
				
				return;
			}

			for(int i=0; i <= std::min(maxParticlesPerSite, N - count); i++){
				// Try putting i objects in the current box
				arrangement[pos] = i;
				generateArrangements(particlePositions, arrangement, pos + 1, count + i);
			}
		}
		

		// Prime generation
		std::vector<int> basis::SieveOfEratosthenes(int targetNumberOfPrimes){	
			int sieveBound = - targetNumberOfPrimes * boost::math::lambert_wm1( - exp(-2.) / targetNumberOfPrimes);
					
			std::vector<int> primes;
			primes.reserve(sieveBound+1);
			
			std::vector<bool> isPrime(sieveBound+1, true);
		   
			for(int i = 2; i*i <= sieveBound; i++){
				// If i is prime, all the multiples of i (except for i) should be marked as non-prime
				if(isPrime[i] == true){
					for (int j = i*2; j <= sieveBound; j += i){
						isPrime[j] = false;
					}
				}
			}
			
			// Collect all the primes in a vector, starting from i=2 (i=0, i=1 are not primes)
			for(int i = 2; i <= sieveBound; i++){
				if(isPrime[i]){
					primes.push_back(i);
				}
			}
			
			// Check whether the primes are enough
			if( primes.size() < squareDimension ){
				std::cout << "Prime generation error\n";
				exit(1);
			}			
			
			return primes;
		}

		
		// Basis re-ordering
		void basis::sort(std::vector<std::vector<int>> &focks){
			// Instead of exchanging the rows of the matrix multiple times, I 
			// initialize a vector with increasing integer numbers. I order this vector
			// and I end up with a map from the initial unordered rows to the final ones
			// I then copy the rows from the old matrix to the correct place in a new matrix

			// Map vector
			std::vector<int> map(focks.size());
			std::iota(map.begin(), map.end(), 0);

			// Sort according to the magnitude of the tags. Lowest is smallest
			std::sort(map.begin(), map.end(),
					  [&](int a, int b) { return tags[a] < tags[b]; });

			// "Copy" in a reordered way (without making a full copy of the basis, so as to save memory)
			std::unordered_set<int> seenElements;
			seenElements.reserve(focks.size());
			
			for(uint state=0; state<focks.size(); state++){
				if(seenElements.find(state) == seenElements.end()){
					double tmpTag = tags[state];
					std::vector<int> tmpFock = focks[state];
					
					int flag = state;
					seenElements.insert(flag);
					
					while( true ){
						if( map[flag] == state ){
							break;
						}
						
						tags[flag] = tags[ map[flag] ];
						focks[flag] = focks[ map[flag] ];
						
						flag = map[flag];
						
						seenElements.insert( flag );
					}
					
					focks[ flag ] = tmpFock;
					tags[ flag ] = tmpTag;
				}
			}
			
			return;
		}

		// Public
		// Tag function
		double basis::tag(const std::vector<int> &occupiedSites){
			double tag = 0.;
			
			for(auto site : occupiedSites){
				tag += prime_log[site];
			}
			
			return tag;
		}
		
		double basis::tag_fromConfiguration(const std::vector<int> &configuration){
			double tag = 0.;
			
			for(uint site=0; site<configuration.size(); site++){
				tag += prime_log[site] * configuration[site];
			}
			
			return tag;
		}


		int basis::tagSearch(double target){
 			int size = tags.size();
			
			int left = 0;
			int right = size - 1;

    			while(left <= right){
				int mid = left + (right - left) / 2;

        			// Check if target is present at mid
        			if( std::abs( tags[mid] - target ) < 1e-13 ){
        			    return mid;
        			}
        
       				// If target greater, ignore left half
        			if(tags[mid] < target){
    			  	      left = mid + 1;
        			}
       				// If target is smaller, ignore right half
        			else{
            				right = mid - 1;
		        	}
		    	}

		    	// Target not present in array
		    	return -1;
		}

		// Progress bar
		void basis::progress_bar(double percentage){  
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


		// Basis generation
		std::vector<std::vector<int>> basis::fockStatesGenerate(){
			// Generate the basis
			double guessSize = 10. * boost::math::binomial_coefficient<double>(squareDimension, N);
			
			std::vector<std::vector<int>> particlePositions;
			particlePositions.reserve( (int)guessSize );
			std::vector<int> arrangement(squareDimension, 0);
			
			if(printInfo) std::cout << "\nGenerating the basis...\n";
			
			if(printInfo) std::cout << "\tGenerating arrangements of N = " << N << " particles in M = " << squareDimension << " lattice sites, allowing for " << maxParticlesPerSite << " particles per site... ";
			fflush(stdout);
			generateArrangements(particlePositions, arrangement, 0, 0);
			if(printInfo) std::cout << "Done. Number of arrangemenrs is " << particlePositions.size() << std::endl;
						
			// Generate the tags
			if(printInfo) std::cout << "\tGenerating the primes... ";
			fflush(stdout);			
			std::vector<int> primesLists = SieveOfEratosthenes( squareDimension );
			
			prime_log.resize(primesLists.size());
			for(uint p=0; p<primesLists.size(); p++){
				prime_log[p] = std::log((double)primesLists[p]) / std::log(2.);
			}
			if(printInfo) std::cout << "Done" << std::endl;

			if(printInfo) std::cout << "\tGenerating the tags... ";
			fflush(stdout);					
			tags.resize(particlePositions.size());
			for(uint state=0; state<particlePositions.size(); state++){
				tags[state] = tag( particlePositions[state] );
			}
			if(printInfo) std::cout << "Done" << std::endl;
			
			// Verify there are no duplicates in the generalized tags
			if(printInfo) std::cout << "\tChecking for duplicated tags... ";
			fflush(stdout);			
			{
				std::unordered_set<double> seenElements0;
				for(double element : tags) {
					if(seenElements0.find(element) != seenElements0.end()) {
						std::cout << "\n\n\tThere are duplicated elements!!! Terminating\n";
						exit(1);
					}
					seenElements0.insert(element);
				}
			}
			if(printInfo) std::cout << "Done" << std::endl;
						
			
			// Sort the basis so that we get increasing hash codes						
			if(printInfo) std::cout << "\tSorting... ";
			fflush(stdout);	

			sort(particlePositions);
														
			if(printInfo) std::cout << "Done" << std::endl;
			
			// Check for self-consistency
			if(printInfo) std::cout << "\tCheck... ";
			fflush(stdout);				
			for(uint state=0; state<particlePositions.size(); state++){
				double hash_code = tag( particlePositions[state] );
				
				int fstate = tagSearch(hash_code);
				
				if( fstate == -1 ){
					std::cout << "Error: tag not found in vector\n";
					exit(1);
				}
				if( tags[state] != hash_code ){
					std::cout << "Sorted tag does not correspond to the listed one. Check source code." << std::endl;
					exit(1);					
				}
				if( state != fstate ){
					std::cout << "Tag search does not correspond to the state. Check bisection tag search function." << std::endl;
					std::cout << "Targetted state: " << state << "\tFound: " <<  fstate << "\n";
					printf("Generated hash code - target state: %+.30lf\n", hash_code);
					printf("Tabulated hash - target state     : %+.30lf\n", tags[state]);
					printf("Tabulated hash - found state      : %+.30lf\n", tag( particlePositions[fstate] ));
					exit(1);
				}
			}
			if(printInfo) std::cout << "Done" << std::endl;			
			
			
			return particlePositions;
		}
	
		std::vector<std::vector<int>> basis::symmetryFockStatesGenerate(){
			unsymmetrized_focks = fockStatesGenerate();
			int originalFockSize = unsymmetrized_focks.size();			

			// Now applying the symmetry to reduce the basis...
			if(printInfo) std::cout << "\tApplying symmetry to reduce the basis size... \n";
			fflush(stdout);
			
			equivalentStatesTags.resize(0);
			equivalentStatesTags.reserve( originalFockSize );
						
			distanceFromReference.resize(originalFockSize, std::make_pair(0, 0));
			
			symmetryGroup.resize(originalFockSize);
			symmetryGroupInverse.resize(0);
			symmetryGroupInverse.reserve( (int)( 1.1 * originalFockSize / magnetic_translation ) );
			
			std::unordered_set<int> removeList;
			removeList.reserve( originalFockSize );
			
			int percentage = 0, new_percentage;
			
			for( uint state = 0; state < originalFockSize; state++ ){
				new_percentage = (int)((double)(state) / originalFockSize * 100);
				if( new_percentage != percentage ){
					percentage = new_percentage;
					if(printInfo) progress_bar( percentage );
				}

				if( removeList.find(state) == removeList.end() ){
					std::vector<int> tmp_group(0);
					tmp_group.reserve( symmetry_sectors );
					tmp_group.push_back( state );
					
					int cumulative_x_translations = 0;
					int cumulative_y_translations = 0;
					
					// Find all the symmetry-equivalent states, and save their hashes
					std::vector<int> occupiedSites = unsymmetrized_focks[state];

					double hash;
					std::vector<double> tmpHashes;
					tmpHashes.reserve(symmetry_sectors);
					tmpHashes.push_back( tag( occupiedSites ) );
					
					bool already_removed;

					for(uint sy=0; sy<ny; sy++){
						for(uint sx=0; sx<nx/magnetic_translation; sx++){
							// Apply the symmetry operations along X
							for( int n=0; n<N; n++ ){
								std::pair<int, int> ij = array2lattice( occupiedSites[n] );
								std::pair<int, int> transformed_ij = Tx(ij);

								occupiedSites[n] = lattice2array( transformed_ij );
							}
							
							cumulative_x_translations++;
							
							// Compute its hash
							hash = tag( occupiedSites );

							// Check whether the state was already listed
							already_removed = false;
							for( auto h : tmpHashes ){
								if( std::abs( hash - h ) < 1e-13 ){
									already_removed = true;
								}
							}
							
							if( already_removed == false ){
								// Push back the hash and remove the state
								// It is slow to erase the vectors. It is more efficient to note down the states which need to be deleted
								tmpHashes.push_back(hash);
								
								int symmetryRotatedState = tagSearch(hash);
								removeList.insert(symmetryRotatedState);					
								
								// Keep track of the symmetry operations I did on the reference state
								distanceFromReference[symmetryRotatedState] = std::make_pair( cumulative_x_translations%(nx/magnetic_translation), cumulative_y_translations%ny );
								
								// Keep track of the element
								tmp_group.push_back( symmetryRotatedState );
							}
						}

						cumulative_x_translations = 0;
												
						// Apply the symmetry operations along Y
						for( int n=0; n<N; n++ ){
							std::pair<int, int> ij = array2lattice( occupiedSites[n] );
							std::pair<int, int> transformed_ij = Ty(ij);

							occupiedSites[n] = lattice2array( transformed_ij );
						}

						cumulative_y_translations++;
						
						// Compute its hash
						hash= tag( occupiedSites );

						// Check whether the state was already listed
						already_removed = false;
						for( auto h : tmpHashes ){
							if( std::abs( hash - h ) < 1e-13 ){
								already_removed = true;
							}
						}
							
						if( already_removed == false ){
							// Push back the hash and remove the state
							// It is slow to erase the vectors. It is more efficient to note down the states which need to be deleted
							tmpHashes.push_back(hash);
							
							int symmetryRotatedState = tagSearch(hash);
							removeList.insert(symmetryRotatedState);
							
							// Keep track of the symmetry operations I did on the reference state
							distanceFromReference[symmetryRotatedState] = std::make_pair( cumulative_x_translations% (nx/magnetic_translation), cumulative_y_translations%ny );

							// Keep track of the element
							tmp_group.push_back( symmetryRotatedState );
						}
					}

					equivalentStatesTags.push_back( tmpHashes );
					symmetryGroupInverse.push_back( tmp_group );
				}
			}

			// Invert the map: for each fock state, tell in which symmetry group they are
			for(uint g=0; g<symmetryGroupInverse.size(); g++){
				for( auto el : symmetryGroupInverse[g] ){
					symmetryGroup[el] = g;
				}
			}
		
			/*
			std::cout << "\n";
			for( uint state = 0; state < originalFockSize; state++ ){
				std::cout << "State: " << state << "\t symmetry group: " << symmetryGroup[state] << "\n";
			}
			std::cout << "\n\n\n";
			for(uint a=0; a<symmetryGroupInverse.size(); a++){
				std::cout << "Group: " << a << "\t\tElements: ";
				for(auto b : symmetryGroupInverse[a] ){
					std::cout << b << " ";
				}
				std::cout << "\n";
			}
			//*/
			
			// Removing states is inefficient when they are removed at the beginning of the vector. It is much more convenient to make a copy without the elements that would get deleted
			if(printInfo) std::cout << "\n\t\tCopying... ";
			fflush(stdout);
			std::vector<std::vector<int>> fock;
			fock.reserve( (int) ( 1.1 * originalFockSize / symmetry_sectors ) );
			
			for( uint state = 0; state < originalFockSize; state++ ){
				if( removeList.find(state) == removeList.end() ){
					fock.push_back( unsymmetrized_focks[state] );
				}
			}

			if(printInfo) std::cout << "Done\n";
			
			// Sanity checks...
			int cumulativeSize = 0;
			for(uint i=0; i<fock.size(); i++){
				cumulativeSize += equivalentStatesTags[i].size();
			}
			
			if( cumulativeSize != originalFockSize or fock.size() != equivalentStatesTags.size()){
				if( cumulativeSize != originalFockSize ){
					std::cout << "Error! Cumulative size of the symmetry reduced Hilbert space does not match\n";
					std::cout << "Original Fock space size: " << originalFockSize << "\n";
					std::cout << "Cumulative size from symmetry tag vector: " << cumulativeSize << "\n";
				}
				
				if( fock.size() != equivalentStatesTags.size() ){
					std::cout << "\nError! Size mismatch\n";
					std::cout << "Symmetry reduced Fock space size: " << fock.size() << "\n";
					std::cout << "Symmetry tags size: " << equivalentStatesTags.size() << "\n";
					std::cout << "Number of groups of symmetry-related states: " << symmetryGroupInverse.size() << "\n";
				}
				
				exit(1);
			}		
			
			if(printInfo) std::cout << "\t\tSymmetry reduced Hilbert space size: " << fock.size() << "\n\t\tKeeping into account the symmetry we get a total number of " << cumulativeSize << " states\n";

			// Measuring the periods
			symmetryGroupPeriods.resize( symmetryGroupInverse.size() );
			
			for(uint state_group=0; state_group<symmetryGroupInverse.size(); state_group++){
				int reference_state_index = symmetryGroupInverse[state_group][0];
				
				std::vector<int> state = unsymmetrized_focks[reference_state_index];
				double hash = tags[reference_state_index];
				
				int x_period = 1;
				while( true ){
					for( int n=0; n<N; n++ ){
						std::pair<int, int> ij = array2lattice( state[n] );
						std::pair<int, int> transformed_ij = Tx(ij);

						state[n] = lattice2array( transformed_ij );
					}					
					
					if( std::abs( tag( state ) - hash ) < 1e-13 ){
						break;
					}
					
					x_period++;
				}
								
				int y_period = 1;
				while( true ){
					for( int n=0; n<N; n++ ){
						std::pair<int, int> ij = array2lattice( state[n] );
						std::pair<int, int> transformed_ij = Ty(ij);

						state[n] = lattice2array( transformed_ij );
					}					
					
					if( std::abs( tag( state ) - hash ) < 1e-13 ){
						break;
					}
					
					y_period++;
				}			
				
				symmetryGroupPeriods[state_group].d = symmetryGroupInverse[state_group].size();
				symmetryGroupPeriods[state_group].dx = x_period;
				symmetryGroupPeriods[state_group].dy = y_period;
				
				if( x_period * y_period != symmetryGroupInverse[state_group].size() ){
					symmetryGroupPeriods[state_group].extraSymmetry = true;

					int px=-1, py=-1;
					
					for( int X=1; X<x_period; X++){
						// Translate along x and check if the transformation was the identity
						for( int n=0; n<N; n++ ){
							std::pair<int, int> ij = array2lattice( state[n] );
							std::pair<int, int> transformed_ij = Tx(ij);

							state[n] = lattice2array( transformed_ij );
						}
						
						// Compute the tag of this state to make sure no problems are met while transforming along x						
						double tmp_tag = tag( state );
						
						for( int Y=1; Y<y_period+1; Y++){
							// Translate along y and check if the transformation was the identity
							for( int n=0; n<N; n++ ){
								std::pair<int, int> ij = array2lattice( state[n] );
								std::pair<int, int> transformed_ij = Ty(ij);

								state[n] = lattice2array( transformed_ij );
							}

							if( std::abs( tag( state ) - hash ) < 1e-13 ){
								px = X;
								py = Y;
																	
								goto quitLoop;
							}
						}
						if( std::abs( tag( state ) - tmp_tag ) > 1e-13 ){
							std::cout << "Error! Y translation did not wind back to start\n";
							exit(1);
						}
					}
					
					quitLoop:

					if( px == -1 or py == -1 ){
						std::cout << "Error. Un-initialized (px,py) extra translation symmetry. Check the code\n";
						exit(1);
					}
					if( px == 0 or py == 0 ){
						std::cout << "Error. The extra translation symmetry vector (px,py) cannot be parallel to the x or y axis. Check the code\n";
						std::cout << "(px=" << px << ", py=" << py << ")" << "\n";
						
						std::cout << "Products of periods don't match the size of the space\n";
						std::cout << "Period along x: " << x_period << "\n";
						std::cout << "Period along y: " << y_period << "\n";
						std::cout << "Subspace " << state_group << " dimension: " << symmetryGroupInverse[state_group].size() << "\n";
						
						std::cout << "\nThe reference state is: \n";

						std::vector<int> configuration( squareDimension, 0 );
						for(auto site : state){
							configuration[site] += 1;
						}
						for(int j=0; j<ny; j++){
							for(int i=0; i<nx; i++){
								std::cout << configuration[ lattice2array(i,j) ] << " ";
							}
							std::cout << "\n";
						}
						std::cout << "\n";						
						
						exit(1);
					}

					symmetryGroupPeriods[state_group].px = px;
					symmetryGroupPeriods[state_group].py = py;
															
					//std::cout << "The extra 1D symmetry has a lattice-vector (" << px << ", " << py << ")\n";
				}
				else{
					symmetryGroupPeriods[state_group].extraSymmetry = false;

					symmetryGroupPeriods[state_group].px = -1;
					symmetryGroupPeriods[state_group].py = -1;					
				}
			
				/*		
				std::cout << "\nThe " << state_group << " group's reference state is: \n";
				std::vector<int> configuration( squareDimension, 0 );
				for(auto site : state){
					configuration[site] += 1;
				}
				for(int j=0; j<ny; j++){
					for(int i=0; i<nx; i++){
						std::cout << configuration[ lattice2array(i,j) ] << " ";
					}
					std::cout << "\n";
				}		

				std::cout << "Periods: (dx, dy) = (" << x_period << ", " << y_period << ")\td = " << symmetryGroupInverse[state_group].size() << "\n";
				//*/
			}
		
			return fock;
		}
	
		// Basis construction
		basis::basis(){

			return;
		}

		basis::basis(int numberOfParticles, int Nx, int Ny, int q, int maxNumberOfParticlesPerSite, bool printingInfos) : 
								N(numberOfParticles), nx(Nx), ny(Ny), magnetic_translation(q), squareDimension(Nx * Ny), symmetry_sectors(nx*ny / q), maxParticlesPerSite(maxNumberOfParticlesPerSite), printInfo(printingInfos){
						
			symmetry_connected_focks = symmetryFockStatesGenerate();
			
			// Now list all the possibilities of transformations
			std::vector<int> list;
			list.push_back( equivalentStatesTags[0].size() );
			for(uint i=1; i<symmetry_connected_focks.size(); i++){
				if( std::find( list.begin(), list.end(), equivalentStatesTags[i].size() ) == list.end() ){
					list.push_back( equivalentStatesTags[i].size() );
				}
			}
			
			if(printInfo) std::cout << "\t\tThe dimensions of the spaces of Fock states connected by magnetic translations are: ";
			for(uint l = 0; l<list.size()-1; l++){
				if(printInfo) std::cout << list[l] << ", ";
			}
			if(printInfo) std::cout << list[list.size()-1] << "\n\n";
			
			if(printInfo) std::cout << "\tChecking whether there are size mismatchs... ";
			fflush(stdout);
			for(int state=0; state<symmetry_connected_focks.size(); state++){
				if( symmetryGroupInverse[state].size() != equivalentStatesTags[state].size() ){
					std::cout << "Unmatching sizes\n";
					std::cout << "equivalentStatesTags[" << state << "]: " << equivalentStatesTags[state].size() << "\n";
					std::cout << "symmetryGroupInverse[" << state << "]: " << symmetryGroupInverse[state].size() << "\n";
					
					std::cout << "Symmetry group elements in F[" << state << "]: ";
					for(uint s=0; s<symmetryGroupInverse[state].size(); s++){
						std::cout << symmetryGroupInverse[state][s] << " ";
					}
					std::cout << std::endl;
					
					exit(1);
				}
			}
			if(printInfo) std::cout << "Done. No errors encountered" << std::endl;

			// Each symmetry transformed state should have the same symmetry generated tag
			if(printInfo) std::cout << "\tChecking whether the whole set of states is covered... ";
			fflush(stdout);
			int count = 0;
			for(uint state=0; state<symmetryGroupInverse.size(); state++){
				count += symmetryGroupInverse[state].size();
			}
			
			if( count != tags.size() ){
				std::cout << "Something went wrong. Double counting some state?" << std::endl;
				exit(1);
			}
			if(printInfo) std::cout << "Done. No errors encountered" << std::endl;

			// Check for self-consistency
			if(printInfo) std::cout << "\tChecking the search functions... ";
			fflush(stdout);
			
			for(int state=0; state<unsymmetrized_focks.size(); state++){				
				std::vector<int> symmetryTransformedState = unsymmetrized_focks[state];

				int state_group = symmetryGroup[state];
				int reference_state_index = symmetryGroupInverse[state_group][0];

				// Check whether the given state is related to the reference one by the correct symmetry transformation
				int x_translations_number = distanceFromReference[state].first;
				for(int tx=0; tx<x_translations_number; tx++){
					for( int n=0; n<N; n++ ){
						std::pair<int, int> ij = array2lattice( symmetryTransformedState[n] );
						std::pair<int, int> transformed_ij = invTx(ij);

						symmetryTransformedState[n] = lattice2array( transformed_ij );
					}
				}
				
				int y_translations_number = distanceFromReference[state].second;
				for(int ty=0; ty<y_translations_number; ty++){
					for( int n=0; n<N; n++ ){
						std::pair<int, int> ij = array2lattice( symmetryTransformedState[n] );
						std::pair<int, int> transformed_ij = invTy(ij);

						symmetryTransformedState[n] = lattice2array( transformed_ij );
					}
				}
				
				// Do some hashing
				double hash = tag( symmetryTransformedState );
				int transformed_state_index = tagSearch(hash);

				int group = symmetryGroup[transformed_state_index];
				
				// Check whether the group index is preserved
				if( group != state_group ){
					std::cout << "There is an inconsistency in the indexing: wrong group\n";
					exit(1);
				}

				// Check whether I indeed got the reference state
				if( transformed_state_index != reference_state_index ){
					std::cout << "There is an inconsistency in the indexing at F[" << state << "]: the reached state is not the reference one\n";
					std::cout << "Reference state index: " << reference_state_index << "\n";
					std::cout << "Hashed index: " << transformed_state_index << "\n";
					
					std::cout << "Group of the symmetry transformed state: " << group << "\n";
					std::cout << "Group of the original state: " << state_group << "\n";
					
					std::cout << "And here is the group: ";
					for(auto el :  symmetryGroupInverse[state_group] ){
						std::cout << el << " ";
					}
					std::cout << "\n";
					exit(1);
					
					std::cout << "Starting state:\n";
					std::vector<int> original_configuration( squareDimension, 0 );
					for(auto site : unsymmetrized_focks[state]){
						original_configuration[site] += 1;
					}
					for(int j=0; j<ny; j++){
						for(int i=0; i<nx; i++){
							std::cout << original_configuration[ lattice2array(i,j) ] << " ";
						}
						std::cout << "\n";
					}
					std::cout << "\n";
					
					
					std::cout << "Final state:\n";
					std::vector<int> final_configuration( squareDimension, 0 );
					for(auto site : symmetryTransformedState){
						final_configuration[site] += 1;
					}
					for(int j=0; j<ny; j++){
						for(int i=0; i<nx; i++){
							std::cout << final_configuration[ lattice2array(i,j) ] << " ";
						}
						std::cout << "\n";
					}
					std::cout << "\n";
					
					
					std::cout << "Reference state F[" << reference_state_index << "]:\n";
					std::vector<int> reference_configuration( squareDimension, 0 );
					for(auto site : unsymmetrized_focks[reference_state_index]){
						reference_configuration[site] += 1;
					}
					for(int j=0; j<ny; j++){
						for(int i=0; i<nx; i++){
							std::cout << reference_configuration[ lattice2array(i,j) ] << " ";
						}
						std::cout << "\n";
					}		
					std::cout << "\n";
					
					
					std::cout << "Transformed state F[" << transformed_state_index << "]:\n";
					std::vector<int> transformed_configuration( squareDimension, 0 );
					for(auto site : unsymmetrized_focks[transformed_state_index]){
						transformed_configuration[site] += 1;
					}
					for(int j=0; j<ny; j++){
						for(int i=0; i<nx; i++){
							std::cout << transformed_configuration[ lattice2array(i,j) ] << " ";
						}
						std::cout << "\n";
					}					
					std::cout << "\n";
					
					exit(1);
				}

			}
			if(printInfo) std::cout << "Done. No errors encountered\n\n" << std::endl;
						
			return;
		}

		// Overloading the assignment operator
		basis& basis::operator=(const basis& otherBasis){
			// Check for self-assignment
			if (this == &otherBasis) {
				return *this; // Return the current object
			}

			// Perform the assignment
			N = otherBasis.N;
			maxParticlesPerSite = otherBasis.maxParticlesPerSite;
			nx = otherBasis.nx;
			ny = otherBasis.ny;
			squareDimension = otherBasis.squareDimension;
			symmetry_sectors = otherBasis.symmetry_sectors;
			magnetic_translation = otherBasis.magnetic_translation;			
						
			prime_log = otherBasis.prime_log;
			tags = otherBasis.tags;
									
			symmetryGroupInverse = otherBasis.symmetryGroupInverse;
			symmetryGroupPeriods = otherBasis.symmetryGroupPeriods;
			symmetryGroup = otherBasis.symmetryGroup;
			
			equivalentStatesTags = otherBasis.equivalentStatesTags;
			distanceFromReference = otherBasis.distanceFromReference;
			
			unsymmetrized_focks = otherBasis.unsymmetrized_focks;
			symmetry_connected_focks = otherBasis.symmetry_connected_focks;
			
			return *this; // Return the updated object
		}

}
