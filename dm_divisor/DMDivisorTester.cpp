#include "DMDivisorTester.h"

#if defined(USE_OPENCL) || defined(USE_METAL)
#include "../core/GpuKernel.h"
#include "mmcl_kernel.gpu.h"
#endif

void  DMDivisorTester::TestTerms(std::vector<std::vector<bool>> km40, std::vector<std::vector<bool>> km41)
{
   uint64_t termsTested = 0, termsEvaluated = 0;
   uint32_t secondsPerTest, testsPerSecond, factorsFound;
   double   percentTermsRequiringTest;
   time_t   startTime, endTime;

   startTime = time(NULL);
   
#if defined(USE_OPENCL) || defined(USE_METAL)
   if (ii_N >= 521 && ii_N <= 110503)
   {
      ip_DMDivisorApp->WriteToConsole(COT_OTHER, "Checking for Double-Mesenne divisors with GPU");
      
      factorsFound = TestWithGpu(km40, km41, termsEvaluated, termsTested);
   }
   else
   {
      ip_DMDivisorApp->WriteToConsole(COT_OTHER, "Checking for Double-Mesenne divisors with CPU due to no GPU logic for the MM");

      factorsFound = TestWithCpu(km40, km41, termsEvaluated, termsTested);
   }
#else
   ip_DMDivisorApp->WriteToConsole(COT_OTHER, "Checking for Double-Mesenne divisors with CPU");

   factorsFound = TestWithCpu(km40, km41, termsEvaluated, termsTested);
#endif
   
   endTime = time(NULL);
   
   if (il_ExpectedTerms != termsTested)
      FatalError("Expected to test %" PRIu64" terms, but tested %" PRIu64" terms                                                  ", il_ExpectedTerms, termsTested);

   ip_DMDivisorApp->WriteToLog("Double-Mersenne divisibility check for 2^(2^%u-1)-1 finished. %u factors found", ii_N, factorsFound);
   
   percentTermsRequiringTest = (100.0 * (double) termsTested) / (double) termsEvaluated;
   
   if (endTime > startTime)
   {
      testsPerSecond = termsTested / (endTime - startTime);
   
      if (testsPerSecond >= 1)
         ip_DMDivisorApp->WriteToConsole(COT_SIEVE, "Tested %" PRIu64" terms for divisilibity at %u tests per second (%4.2f pct of all k after sieving)                ", 
                        termsTested, testsPerSecond, percentTermsRequiringTest);
      else 
      {
         secondsPerTest = (endTime - startTime) / termsEvaluated;
               
         ip_DMDivisorApp->WriteToConsole(COT_SIEVE, "Tested %" PRIu64" terms for divisilibity at %u seconds per test (%4.2f pct of all k after sieving)                ", 
                        termsTested, secondsPerTest, percentTermsRequiringTest);
      }
   }

   uint64_t totalSeconds = endTime - startTime;

   ip_DMDivisorApp->WriteToConsole(COT_OTHER, "Double-Mersenne divisibility checking completed in %" PRIu64" seconds.  %u factors found                                ",
                  totalSeconds, factorsFound);
}

uint32_t  DMDivisorTester::TestWithCpu(std::vector<std::vector<bool>> km40, std::vector<std::vector<bool>> km41, uint64_t &termsEvaluated, uint64_t &termsTested)
{
   time_t   lastCheckPointTime;
   time_t   startTime, currentTime;
   uint32_t factorsFound = 0;
   FILE    *fPtr;
   mpz_t    rem, mTwo, mp, mpP1, kTemp, dmf;
   lastCheckPointTime = startTime = currentTime = time(NULL);
            
   mpz_init(rem);
   mpz_init(mTwo);
   mpz_init(mp);
   mpz_init(mpP1);
   mpz_init(kTemp);
   mpz_init(dmf);
   
   mpz_set_ui(mpP1, 2);
   mpz_pow_ui(mpP1, mpP1, ii_N);
   mpz_sub_ui(mp, mpP1, 1);
   mpz_set_ui(mTwo, 2);

   for (uint64_t k=il_MinK; k<=il_MaxK; k++)
   {
      termsEvaluated++;
      
      uint64_t km4 = k % 4;

      if (km4 > 1)
         continue;

      uint64_t bit = BIT_K(k);
      uint64_t idx = IDX_K(k); 

      if (km4 == 0 && !km40[idx][bit])
         continue;

      if (km4 == 1 && !km41[idx][bit])
         continue;

      currentTime = time(NULL);
      termsTested++;
      
#ifdef WIN32
      // Even though built with 64-bit limbs, mpz_set_ui doesn't
      // populate kTemp correctly when k > 32 bits.
      mpz_set_ui(kTemp, k >> 32);
      mpz_mul_2exp(kTemp, kTemp, 32);
      mpz_add_ui(kTemp, kTemp, k & (0xffffffff));
#else
      mpz_set_ui(kTemp, k);
#endif

      mpz_mul(dmf, kTemp, mp);
      mpz_mul_ui(dmf, dmf, 2);
      mpz_add_ui(dmf, dmf, 1);

      // Compute 2^(2^n) % dmf.  If == 2, then we have a factor of 2^(2^n-1)-1.
      mpz_powm(rem, mTwo, mpP1, dmf);

      if (mpz_cmp_ui(rem, 2) == 0)
      {
         factorsFound++;
         ip_DMDivisorApp->WriteToConsole(COT_OTHER, "Found factor 2*%" PRIu64"*(2^%u-1)+1 of 2^(2^%u-1)-1", k, ii_N, ii_N);
         
         fPtr = fopen("dm_factors.txt", "a+");
         fprintf(fPtr, "Found factor 2*%" PRIu64"*(2^%u-1)+1 of 2^(2^%u-1)-1\n", k, ii_N, ii_N);
         fclose(fPtr);
      }

      // Report once every 10 seconds.
      if (currentTime >= lastCheckPointTime + 10)
      {
         CheckPoint(startTime, k, termsEvaluated, termsTested);

         lastCheckPointTime = currentTime;
      }
   }

   mpz_clear(rem);
   mpz_clear(mTwo);
   mpz_clear(mp);
   mpz_clear(mpP1);
   mpz_clear(kTemp);
   mpz_clear(dmf);
   
   return factorsFound;
}

#if defined(USE_OPENCL) || defined(USE_METAL)

#define K_LENGTH 3              // enough up to k < 95 bits

// marks set at the end of the buffers to detect buffer corruption
#define FOOL_MARK 0xaa55aa55  // written by gpu
#define DEBUG_MARK 0xf0f0f0f0 // written by host

uint32_t  DMDivisorTester::TestWithGpu(std::vector<std::vector<bool>> km40, std::vector<std::vector<bool>> km41, uint64_t &termsEvaluated, uint64_t &termsTested)
{
   char        defines[10][50];
   const char *preKernelSources[10];
   uint32_t    defineCount = 0, idx;
   uint32_t    factorsFound = 0, workSize, primesPerKernelExecution;
   GpuKernel  *theKernel;
   uint32_t    vectorSize = ip_DMDivisorApp->GetVectorSize();
   time_t      startTime, currentTime, lastCheckPointTime;

   dmm_init();
   
   snprintf(defines[defineCount++], 50, "#define MM %u", ii_N);
   snprintf(defines[defineCount++], 50, "#define K_LENGTH %u", K_LENGTH);
   snprintf(defines[defineCount++], 50, "#define M_LENGTH %u", dmm->len_q);
   snprintf(defines[defineCount++], 50, "#define VECTOR_LENGTH %u", vectorSize);
   snprintf(defines[defineCount++], 50, "#define SCRATCH_LENGTH %u", dmm->len_tmp);

   for (idx=0; idx<defineCount; idx++)
      preKernelSources[idx] = defines[idx];
   
   preKernelSources[idx] = 0;

   theKernel = (GpuKernel *) ip_DMDivisorApp->GetGpuDevice()->CreateKernel("mmcl_kernel", mmcl_kernel, preKernelSources);
   
   // workSize = optimal number of elements per work group times number of work groups
   // This is multiplied by the vectorSize to compute the number of primes we accumulate before executing the kernel
   workSize = theKernel->GetDeviceMaxWorkGroupSize() * ip_DMDivisorApp->GetWorkGroups();
   primesPerKernelExecution = workSize * vectorSize;
   
   ip_DMDivisorApp->WriteToConsole(COT_OTHER, "%u terms tested per kernel", primesPerKernelExecution);
   
   uint32_t elementsInBuffer = primesPerKernelExecution * (dmm->len_q + K_LENGTH + 2);
   uint32_t elementsInScratch = primesPerKernelExecution * dmm->len_tmp;

   //printf("%u %u\n", dmm->len_q, dmm->len_tmp);
   //printf("%u %u %u\n", theKernel->GetDeviceMaxWorkGroupSize(), ip_DMDivisorApp->GetWorkGroups(), vectorSize);
   //printf("%u %u %u\n", primesPerKernelExecution, elementsInBuffer, elementsInScratch);
   
   bufferIn = (uint32_t *) theKernel->AddCpuArgument("bufferIn", sizeof(uint32_t), elementsInBuffer);
   bufferOut = (uint32_t *) theKernel->AddGpuArgument("bufferOut", sizeof(uint32_t), elementsInBuffer, bufferIn);
   scratch = (uint32_t *) theKernel->AddSharedArgument("bufferOut", sizeof(uint32_t), elementsInScratch);
   
   il_k = (uint64_t *) xmalloc(primesPerKernelExecution, sizeof(dmm_gmp_t), "k");

   uint32_t *ptr_tmp = bufferIn;
   uint32_t  termsAccumulated = 0, termInVector = 0;
   
   startTime = lastCheckPointTime = time(NULL);

   for (uint64_t k=il_MinK; k<=il_MaxK; k++)
   {
      termsEvaluated++;
      
      uint64_t km4 = k % 4;

      if (km4 > 1)
         continue;

      uint64_t bit = BIT_K(k);
      uint64_t idx = IDX_K(k); 

      if (km4 == 0 && !km40[idx][bit])
         continue;

      if (km4 == 1 && !km41[idx][bit])
         continue;

      dmm_next(k);

      // Given a multi-precision value nx with q 32-bit words.  Write nx as
      //    nx = nx_0, nx_1 ... nx_q
      // where nx_0 is the lowest 32 bits of nx, and nx_q is the highest 32 bits of nx.
      //
      // Given a vector of length 4, the array of values will look like this:
      //    n1_0 n2_0 n3_0 n4_4 ... n1_q n2_q n3_q n4_q
      //
      // To the GPU we have a uint4[] vector called v where
      //    v[0].x = n1_0 ... v[q].x = n1_q
      //    v[0].y = n2_0 ... v[q].x = n2_q 
      //    v[0].z = n3_0 ... v[q].x = n3_q 
      //    v[0].w = n4_0 ... v[q].x = n4_q
      //
      //  v[q+1] would start the next set of 4 multi-precision values.
      
      // copy the start value 2 (in montgomery form, spread as expected for vectors)
      dmm_mset_stride(&ptr_tmp[termInVector], dmm->len_q, dmm->two, vectorSize);
      dmm_mset_stride(&ptr_tmp[termInVector + vectorSize * dmm->len_q], K_LENGTH, dmm->b, vectorSize);
      ptr_tmp[termInVector + vectorSize * (dmm->len_q + K_LENGTH)] = 0;
      ptr_tmp[termInVector + vectorSize * (dmm->len_q + K_LENGTH + 1)] = DEBUG_MARK;

      il_k[termsAccumulated] = k;
      
      termsTested++;
      termsAccumulated++;
      
      if (++termInVector == vectorSize)
      {
         ptr_tmp += vectorSize * (dmm->len_q + K_LENGTH + 2);
         termInVector = 0;
      }

      if (termsAccumulated == primesPerKernelExecution)
      {
         theKernel->Execute(workSize);

         if (ip_DMDivisorApp->VerifyGpuCalculations())
            VerifyGpuCalculations(bufferOut, termsAccumulated);

         factorsFound += CheckForGpuFactor(bufferOut, termsAccumulated);

         currentTime = time(NULL);

         // Report once every 10 seconds.
         if (currentTime >= lastCheckPointTime + 10)
         {
            CheckPoint(startTime, k, termsEvaluated, termsTested);

            lastCheckPointTime = currentTime;
         }
         
         ptr_tmp = bufferIn;
         termsAccumulated = 0;
         termInVector = 0;
      }      
   }

   if (termsAccumulated > 0)
   {
      theKernel->Execute(workSize);
      
      if (ip_DMDivisorApp->VerifyGpuCalculations())
         VerifyGpuCalculations(bufferOut, termsAccumulated);
         
      factorsFound += CheckForGpuFactor(bufferOut, termsAccumulated);
   }

   xfree(dmm);
   xfree(il_k);
   delete theKernel;
   
   return factorsFound;
}

// initialisations for scanning q = 1+2*k*(2^p-1)
void  DMDivisorTester::dmm_init(void)
{
   dmm = (dmm_gmp_t *) xmalloc(1, sizeof(dmm_gmp_t), "dmm");
   
   mpz_t maxk;
   
   mpz_init(dmm->a);
   mpz_init(dmm->i);
   mpz_init(dmm->two);
   mpz_init(dmm->b);
   mpz_init(dmm->q);
   mpz_init(dmm->k);
   mpz_init(maxk);
   mpz_init(tmp1);
   mpz_init(tmp2);

   // 2^63, the maximum value of k from dmdsieve
   mpz_set_str(maxk, "9223372036854775808", 0);

   // largest possible modulus
   mpz_mul_2exp(dmm->q, maxk, ii_N);
   mpz_sub(dmm->q, dmm->q, maxk); // maxk*Mp
   mpz_add(dmm->q, dmm->q, dmm->q);  // 2 * maxk*mp
   mpz_add_ui(dmm->q, dmm->q, 1);    // q = 1 + 2*maxk*Mp

   mpz_div_2exp(dmm->a, dmm->q, ii_N); // q = (a << p) - b
   mpz_add_ui(dmm->b, dmm->a, 1);

   unsigned len_q = (mpz_sizeinbase(dmm->q, 2) + 31) / 32;
   unsigned len_a = (mpz_sizeinbase(dmm->a, 2) + 31) / 32;
   if (len_a > K_LENGTH)
   {
      // unexpected overflow, because of rounding of exact calculation
      // root cause : input parameter k too large for K_LENGTH
      FatalError("Input range too large or #define K_LENGTH too small\n");
   }

   // a little bit oversized (by a few words) temporary global memory (see opencl code)
   unsigned len_tmp = 6 * (len_q + 2) + 3 * (K_LENGTH + 1) + 6;

   // round up to a cache line boundary (128 bytes = 32 words)
   dmm->len_tmp = (len_tmp + 31) & (~31);
   dmm->len_q = len_q;

   // fill buffer with non-zero value
   mpz_set_ui(dmm->two, 2);
}

// compute a possible valid value for k in the range [k1, k2]
void  DMDivisorTester::dmm_next(uint64_t k)
{
#ifdef WIN32
   // Even though built with 64-bit limbs, mpz_set_ui doesn't
   // populate kTemp correctly when k > 32 bits.
   mpz_set_ui(dmm->k, k >> 32);
   mpz_mul_2exp(dmm->k, dmm->k, 32);
   mpz_add_ui(dmm->k, dmm->k, k & (0xffffffff));
#else
   mpz_set_ui(dmm->k, k);
#endif

   // compute the modulus q = 1 + 2 * k * (2^p-1)
   mpz_mul_2exp(dmm->q, dmm->k, ii_N);
   mpz_sub(dmm->q, dmm->q, dmm->k); // k * (2^p -1)
   mpz_add(dmm->q, dmm->q, dmm->q);  // 2 * k * (2^p-1)
   mpz_add_ui(dmm->q, dmm->q, 1);    // q = 1 + 2 * k * (2^p-1)

   // compute (a << p) - b from q and p
   mpz_div_2exp(dmm->b, dmm->q, ii_N);
   mpz_add_ui(dmm->a, dmm->b, 1);

   // log2 (b)
   dmm->len_b = (mpz_sizeinbase(dmm->a, 2) + 31) / 32;

   // two = 2/(a^2) % q in montgomery mode
#if 0
   mpz_mul(tmp1, dmm->a, dmm->a);
   uint32_t zz = mpz_invert(dmm->i, tmp1, dmm->q); // TODO : much faster way
   if (zz == 0)
      FatalError("something isn't right\n");
   
   mpz_mul_2exp(tmp1, dmm->i, 1);
   mpz_mod(dmm->two, tmp1, dmm->q);        
#else
   // faster way
   // let tmp2 = (2^s-1)
   // let tmp1 = (2^s-1) mod a
   mpz_set_ui(tmp2, 1);
   mpz_mul_2exp(tmp1, tmp2, ii_N);
   mpz_sub_ui(tmp2, tmp1, 1);
   mpz_mod(tmp1, tmp2, dmm->a);  // TODO : mpz_powm(2, s, a) - 1    might be faster than (2^s-1) % a

   // (1/(a^2)) mod q = tmp1 * tmp2 - (tmp2 - tmp1 ) / a
   mpz_mul(dmm->i, tmp2, tmp1);
   mpz_sub(tmp2, tmp2, tmp1);
   mpz_divexact(tmp2, tmp2, dmm->a);
   mpz_sub(dmm->i, dmm->i, tmp2);    
   // (2/(a^2)) mod q = (2 * (1/(a^2))) % q
   mpz_add(dmm->two, dmm->i, dmm->i);
   mpz_mod(dmm->two, dmm->two, dmm->q);    
#endif
}

// copy GMP number to buffer with 0 padding if needed
void  DMDivisorTester::dmm_mset_stride(uint32_t *d, unsigned len_d, mpz_t v, unsigned vector_length)
{
   unsigned i = 0;
   unsigned j = 0;
   mpz_set(tmp1, v);
   while (i < len_d)
   {
      d[j] = (uint32_t)mpz_get_ui(tmp1);
      mpz_div_2exp(tmp1, tmp1, 32);
      i += 1;
      j += vector_length;
   }
}

// get GMP number from buffer
void  DMDivisorTester::dmm_mget_stride(mpz_t r, uint32_t *a, unsigned len_a, unsigned vector_length)
{
   unsigned i = len_a;
   unsigned j = vector_length * len_a;
   mpz_set_ui(r, 0);
   while (i)
   {
      i -= 1;
      j -= vector_length;
      mpz_mul_2exp(r, r, 32);
      mpz_add_ui(r, r, a[j]);
   }
}

void  DMDivisorTester::VerifyGpuCalculations(uint32_t *bufferOut, uint32_t termsAccumulated)
{
   mpz_t    cpuRem, gpuRem, mTwo, mp, mpP1, kTemp, dmf;
   mpz_t    bTemp, aTemp, qTemp;
   uint32_t vectorSize = ip_DMDivisorApp->GetVectorSize();
   uint32_t termInVector = 0;

   mpz_init(cpuRem);
   mpz_init(gpuRem);
   mpz_init(mTwo);
   mpz_init(mp);
   mpz_init(mpP1);
   mpz_init(dmf);
   mpz_init(kTemp);
   mpz_init(bTemp);
   mpz_init(aTemp);
   mpz_init(qTemp);
   
   mpz_set_ui(mpP1, 2);
   mpz_pow_ui(mpP1, mpP1, ii_N);    // mpP1 = 2^n
   mpz_sub_ui(mp, mpP1, 1);         // mp = (2^n-1)
   mpz_set_ui(mTwo, 2);

   uint32_t *ptr_tmp = bufferOut;
   
   for (uint32_t kIdx=0; kIdx<termsAccumulated; kIdx++)
   {
#ifdef WIN32
      // Even though built with 64-bit limbs, mpz_set_ui doesn't
      // populate kTemp correctly when k > 32 bits.
      mpz_set_ui(kTemp, il_k[kIdx] >> 32);
      mpz_mul_2exp(kTemp, kTemp, 32);
      mpz_add_ui(kTemp, kTemp, il_k[kIdx] & (0xffffffff));
#else
      mpz_set_ui(kTemp, il_k[kIdx]);
#endif

      mpz_mul(dmf, kTemp, mp);
      mpz_mul_ui(dmf, dmf, 2);
      mpz_add_ui(dmf, dmf, 1);            // dmf = 2*k*mp+1

      mpz_powm(cpuRem, mTwo, mpP1, dmf);  // rem = (2^mp-1)%dmf
      mpz_sub_ui(cpuRem, cpuRem, 2);

      // get GPU output
      dmm_mget_stride(qTemp, &ptr_tmp[termInVector], dmm->len_q, vectorSize); // output q
      dmm_mget_stride(bTemp, &ptr_tmp[termInVector + vectorSize * dmm->len_q], K_LENGTH, vectorSize); // output b

      // convert from montgomery r = (r * a^2) % q
      mpz_add_ui(aTemp, bTemp, 1);        // a = b + 1 with q = (a << s) - b
      mpz_div_2exp(aTemp, aTemp, 1);      // rebuild k from a

      if (mpz_cmp(aTemp, kTemp) != 0)
         gmp_printf("Was expecting k = %Zd, but extracted %Zd\n", kTemp, aTemp);

      mpz_add_ui(aTemp, bTemp, 1); // a = b + 1 with q = (a << s) - b
      
      mpz_mul(gpuRem, aTemp, aTemp);
      mpz_mod(gpuRem, gpuRem, dmf);
      mpz_mul(gpuRem, gpuRem, qTemp);
      mpz_mod(gpuRem, gpuRem, dmf);
      
      // compare computed value from GPU with computed value from CPU
      if (mpz_cmp(gpuRem, cpuRem) != 0)
      {
         printf("\nCalculation doesn't match at iteration %u of %u\n",  kIdx, termsAccumulated);
         
         gmp_printf("k        : %Zd\n", kTemp);
         gmp_printf("Computed : %Zd\n", gpuRem);
         gmp_printf("Expected : %Zd\n", cpuRem);

         FatalError("Non-matching calculation");
      }

      if (++termInVector == vectorSize)
      {
         ptr_tmp += vectorSize * (dmm->len_q + K_LENGTH + 2);
         termInVector = 0;
      }
   }

   mpz_clear(cpuRem);
   mpz_clear(gpuRem);
   mpz_clear(mTwo);
   mpz_clear(mp);
   mpz_clear(mpP1);
   mpz_clear(dmf);
   mpz_clear(kTemp);
   mpz_clear(bTemp);
   mpz_clear(aTemp);
   mpz_clear(qTemp);
}

uint32_t DMDivisorTester::CheckForGpuFactor(uint32_t *bufferOut, uint32_t termsAccumulated)
{
   uint32_t factorsFound = 0;
   uint32_t vectorSize = ip_DMDivisorApp->GetVectorSize();
   uint32_t termInVector = 0;

   srand(time(NULL));
   

   uint32_t *ptr_tmp = bufferOut;
   
   for (uint32_t kIdx=0; kIdx<termsAccumulated; kIdx++)
   {
      uint32_t status = ptr_tmp[termInVector + vectorSize * (dmm->len_q + K_LENGTH)];
      uint32_t mark = ptr_tmp[termInVector + vectorSize * (dmm->len_q + K_LENGTH + 1)];

      // Sanity check
      if (mark != FOOL_MARK)
      {
         printf("\nIteration %u of %u status = 0x%" PRIu32 " mark=0x%" PRIx32 "\n", kIdx, termsAccumulated, status, mark);
         
         // junk seen , display the start of result buffer
         for (uint32_t k = 0; k < dmm->len_q && k < dmm->len_tmp && k < 25; k++)
         {
            // should be 2^MP-2 % q in montgomery form
            printf("%8.8" PRIx32 " ", ptr_tmp[termInVector + k * vectorSize]);
         }
         printf(" .... \n");
         for (uint32_t k = dmm->len_q; k < dmm->len_q + K_LENGTH; k++)
         {
            // should be b from modulus (b+1)<<s-b
            printf("%8.8" PRIx32 " ", ptr_tmp[termInVector + k * vectorSize]);
         }
         printf(" .... \n");
         for (uint32_t k = dmm->len_q + K_LENGTH; k < dmm->len_q + K_LENGTH + 2; k++)
         {
            // should be status and 0xaa55aa55
            printf("%8.8" PRIx32 " ", ptr_tmp[termInVector + k * vectorSize]);
         }
         printf(" .... \n");
         FatalError("junk found in output buffer");
      }
      
      if (status == 0)
      {
         char buffer1[50], buffer2[50];
         
         // rebuild k = (b + 1) / 2
         dmm_mget_stride(tmp1, &ptr_tmp[termInVector + vectorSize * dmm->len_q], K_LENGTH, vectorSize);
         mpz_add_ui(tmp2, tmp1, 1);
         mpz_div_2exp(tmp2, tmp2, 1);
         gmp_sprintf(buffer1, "%Zd", tmp2);
         gmp_sprintf(buffer2, "%" PRIu64"", il_k[kIdx]);

         if (strcmp(buffer1, buffer2) != 0)
            FatalError("Was expecting k = %s, but extracted %s\n", buffer2, buffer1);

         factorsFound++;
         ip_DMDivisorApp->WriteToConsole(COT_OTHER, "Found factor 2*%s*(2^%u-1)+1 of 2^(2^%u-1)-1", buffer1, ii_N, ii_N);
         
         FILE *fPtr = fopen("dm_factors.txt", "a+");
         fprintf(fPtr, "Found factor 2*%s*(2^%u-1)+1 of 2^(2^%u-1)-1\n", buffer1, ii_N, ii_N);
         fclose(fPtr);
      }

      if (++termInVector == vectorSize)
      {
         ptr_tmp += vectorSize * (dmm->len_q + K_LENGTH + 2);
         termInVector = 0;
      }

   }

   return factorsFound;
}
#endif

void DMDivisorTester::CheckPoint(time_t startTime, uint64_t k, uint64_t termsEvaluated, uint64_t termsTested)
{
   struct tm   *finish_tm;
   char     finishTimeBuffer[40];
   double   percentCompleted, percentTermsRequiringTest;
   uint64_t kTestedPerSecond, kSecondsPerTest;
   time_t   currentTime = time(NULL), estimatedFinishTime;

   percentCompleted = ((double) (k - il_MinK)) / ((double) (il_MaxK - il_MinK));

   percentTermsRequiringTest = (100.0 * (double) termsTested) / (double) termsEvaluated;
   
   kTestedPerSecond = termsTested / (currentTime - startTime);
   
   estimatedFinishTime = startTime + (currentTime - startTime)/percentCompleted;
   finish_tm = localtime(&estimatedFinishTime);
   strftime(finishTimeBuffer, sizeof(finishTimeBuffer), "%Y-%m-%d %H:%M", finish_tm);
   
   if (kTestedPerSecond >= 1)
      ip_DMDivisorApp->WriteToConsole(COT_SIEVE, " Tested %5.2f pct of range at %" PRIu64" tests per second (%4.2f pct of all k after sieving) ETC %s", 
                     percentCompleted * 100.0, kTestedPerSecond, percentTermsRequiringTest, finishTimeBuffer);
   else 
   {
      kSecondsPerTest = (currentTime - startTime) / termsTested;

      ip_DMDivisorApp->WriteToConsole(COT_SIEVE, " Tested %5.2f pct of range at %" PRIu64" seconds per test (%4.2f pct of all k after sieving) ETC %s", 
                     percentCompleted * 100.0, kSecondsPerTest, percentTermsRequiringTest, finishTimeBuffer);
   }
}
