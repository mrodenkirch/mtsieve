#include <gmp.h>

#include "DMDivisorApp.h"

#if defined(USE_OPENCL) || defined(USE_METAL)
typedef struct
{
    mpz_t a;
    mpz_t i;
    mpz_t two;
    mpz_t b;
    mpz_t q;         // q = 1 + 2*k*(2^p - 1)  =  ((k+1)<<p) - k
    mpz_t k;
    uint32_t len_b;  // b size (words)
    uint32_t len_q;  // modulus size (words)
    uint32_t len_tmp;
} dmm_gmp_t;
#endif

class DMDivisorTester
{
public:
   DMDivisorTester(DMDivisorApp *app, uint32_t n, uint64_t minK, uint64_t maxK, uint64_t termsMinK, uint64_t exectedTerms)
   { 
      ip_DMDivisorApp = app;
      ii_N = n;
      il_MinK = minK;
      il_MaxK = maxK;
      il_TermsMinK = termsMinK;
      il_ExpectedTerms = exectedTerms;
   };

   ~DMDivisorTester(void) {};

   void TestTerms(std::vector<std::vector<bool>> km40, std::vector<std::vector<bool>> km41);
   
private:
#if defined(USE_OPENCL) || defined(USE_METAL)
   uint32_t TestWithGpu(std::vector<std::vector<bool>> km40, std::vector<std::vector<bool>> km41, uint64_t &termsEvaluated, uint64_t &termsTested);
   
   void     VerifyGpuCalculations(uint32_t *bufferIn, uint32_t termsAccumulated);
   
   uint32_t CheckForGpuFactor(uint32_t *bufferIn, uint32_t termsAccumulated);
   
   void     dmm_init(void);
   void     dmm_next(uint64_t k);
   void     dmm_mset_stride(uint32_t *d, uint32_t len_d, mpz_t v, uint32_t vector_length);
   void     dmm_mget_stride(mpz_t r, uint32_t *a, uint32_t len_a, uint32_t vector_length);
#endif

   uint32_t TestWithCpu(std::vector<std::vector<bool>> km40, std::vector<std::vector<bool>> km41, uint64_t &termsEvaluated, uint64_t &termsTested);
   
   void     CheckPoint(time_t startTime, uint64_t k, uint64_t termsEvaluated, uint64_t termsTested);
   
   DMDivisorApp *ip_DMDivisorApp;
   
   uint32_t  ii_N;
   uint64_t  il_MinK;
   uint64_t  il_MaxK;
   uint64_t  il_TermsMinK;
   uint64_t  il_ExpectedTerms;
   uint64_t *il_k;

   uint32_t *bufferIn;
   uint32_t *bufferOut;
   uint32_t *scratch;
   
#if defined(USE_OPENCL) || defined(USE_METAL)
   dmm_gmp_t *dmm;
   mpz_t      tmp1;
   mpz_t      tmp2;
#endif
};
